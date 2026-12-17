"""Render a 16:9 presentation slide with the 3 microbial Table S7 CAS-assay structures and figure legend."""

from io import BytesIO
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "results"
STRUCT_DIR = OUT_DIR / "structures"
STRUCT_DIR.mkdir(parents=True, exist_ok=True)


def render_molecule(smiles: str, smarts_highlight: str | None, out_stem: str, size: tuple[int, int] = (560, 400)) -> Image.Image:
    """Render a crisp 2D chemical structure with explicit OH/NH labels and highlighted chelating motif."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)

    hl_atoms: list[int] = []
    hl_bonds: list[int] = []
    if smarts_highlight:
        pat = Chem.MolFromSmarts(smarts_highlight)
        if pat:
            for match in mol.GetSubstructMatches(pat):
                hl_atoms.extend(match)
            hl_atoms = sorted(set(hl_atoms))
            for bond in mol.GetBonds():
                if bond.GetBeginAtomIdx() in hl_atoms and bond.GetEndAtomIdx() in hl_atoms:
                    hl_bonds.append(bond.GetIdx())

    highlight_color = (0.98, 0.78, 0.52, 0.75)
    atom_colors = {idx: highlight_color for idx in hl_atoms}
    bond_colors = {idx: highlight_color for idx in hl_bonds}

    # Save SVG
    svg_drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    opts = svg_drawer.drawOptions()
    opts.bondLineWidth = 2.4
    opts.padding = 0.14
    opts.addStereoAnnotation = False
    opts.explicitMethyl = False
    svg_drawer.DrawMolecule(
        mol,
        highlightAtoms=hl_atoms,
        highlightBonds=hl_bonds,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
    )
    svg_drawer.FinishDrawing()
    (STRUCT_DIR / f"{out_stem}.svg").write_text(svg_drawer.GetDrawingText(), encoding="utf-8")

    # Save high-DPI PNG
    png_drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    p_opts = png_drawer.drawOptions()
    p_opts.bondLineWidth = 2.4
    p_opts.padding = 0.14
    png_drawer.DrawMolecule(
        mol,
        highlightAtoms=hl_atoms,
        highlightBonds=hl_bonds,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
    )
    png_drawer.FinishDrawing()
    png_bytes = png_drawer.GetDrawingText()
    (STRUCT_DIR / f"{out_stem}.png").write_bytes(png_bytes)
    return Image.open(BytesIO(png_bytes)).convert("RGBA")


def main() -> None:
    cards = [
        {
            "stem": "gallic_acid",
            "title": "A. Gallic Acid (#5)",
            "subtitle": "CNP0133244  |  CAS: Positive (Water)",
            "smiles": "O=C(O)c1cc(O)c(O)c(O)c1",
            "highlight": "c1(O)c(O)c(O)ccc1",
            "ligand": "Catecholate (Trihydroxy)",
            "microbes": "Escherichia coli (bacterium)\nSaccharomyces cerevisiae (yeast)",
            "other": "Also in plants (Visnea, Ardisia)",
            "v2": "SMLC v2: p=0.492 (UNCERTAIN) | Tc=0.571 | 4 donors",
        },
        {
            "stem": "xanthurenic_acid",
            "title": "B. Xanthurenic Acid (#10)",
            "subtitle": "CNP0314213  |  CAS: Positive (DMSO)",
            "smiles": "O=C(O)c1cc(=O)c2cccc(O)c2[nH]1",
            "highlight": "Oc1cccc2c1[nH]ccc2=O",
            "ligand": "8-Hydroxyquinoline",
            "microbes": "Pseudomonas fluorescens (bacterium)",
            "other": "Also in Vitis, Drosophila, Homo sapiens",
            "v2": "SMLC v2: p=0.425 (UNCERTAIN) | Tc=0.351 | 2 donors",
        },
        {
            "stem": "3_4_5_trihydroxybenzaldehyde",
            "title": "C. 3,4,5-Trihydroxybenzaldehyde (#21)",
            "subtitle": "CNP0306277  |  CAS: Positive (DMSO)",
            "smiles": "O=Cc1cc(O)c(O)c(O)c1",
            "highlight": "c1(O)c(O)c(O)ccc1",
            "ligand": "Catecholate (Trihydroxy)",
            "microbes": "Streptomyces lincolnensis (bacterium)",
            "other": "Also in plants (Geum japonicum)",
            "v2": "SMLC v2: p=0.397 (OOD/ABSTAIN) | Tc=0.293 | 3 donors",
        },
    ]

    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor="#F8FAFC")
    ax_bg = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # Header bar
    ax_bg.add_patch(patches.Rectangle((0, 0.87), 1, 0.13, facecolor="#0F172A", edgecolor="none"))
    ax_bg.text(
        0.03,
        0.955,
        "SIDERITE Table S7: Microbial CAS-Assay Compounds & Ligand Motifs",
        fontsize=21,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
    )
    ax_bg.text(
        0.03,
        0.902,
        "Only 3 of 48 experimentally tested compounds have microbial producers (3 bacterial species + 1 yeast; 0 exclusively bacterial siderophores)",
        fontsize=11.5,
        color="#CBD5E1",
        va="center",
    )

    # 3 Structure Cards
    card_w = 0.295
    card_x0 = [0.03, 0.3525, 0.675]
    card_y = 0.205
    card_h = 0.635

    for idx, c in enumerate(cards):
        x = card_x0[idx]
        # Card background
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (x, card_y),
                card_w,
                card_h,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                linewidth=1.5,
            )
        )
        # Card header
        ax_bg.text(x + 0.012, card_y + card_h - 0.032, c["title"], fontsize=13.5, fontweight="bold", color="#0F172A", va="center")
        ax_bg.text(x + 0.012, card_y + card_h - 0.068, c["subtitle"], fontsize=9.8, color="#475569", va="center")

        # Ligand badge
        badge_color = "#FEF3C7" if "Catecholate" in c["ligand"] else "#E0F2FE"
        badge_edge = "#D97706" if "Catecholate" in c["ligand"] else "#0284C7"
        badge_text = "#92400E" if "Catecholate" in c["ligand"] else "#075985"
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (x + 0.012, card_y + card_h - 0.125),
                card_w - 0.024,
                0.036,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=badge_color,
                edgecolor=badge_edge,
                linewidth=1.1,
            )
        )
        ax_bg.text(
            x + card_w / 2,
            card_y + card_h - 0.107,
            f"Ligand: {c['ligand']}",
            fontsize=10.5,
            fontweight="bold",
            color=badge_text,
            ha="center",
            va="center",
        )

        # Molecule image inset (exact downloaded structure PNG with original frame)
        img = Image.open(STRUCT_DIR / "downloaded_exact" / f"{c['stem']}.png").convert("RGBA")
        ax_img = fig.add_axes([x + 0.015, card_y + 0.165, card_w - 0.03, 0.32])
        ax_img.imshow(img)
        ax_img.axis("off")

        # Producer metadata block
        ax_bg.plot([x + 0.012, x + card_w - 0.012], [card_y + 0.150, card_y + 0.150], color="#E2E8F0", lw=1.0)
        ax_bg.text(x + 0.012, card_y + 0.128, "Microbial Producer(s):", fontsize=10.2, fontweight="bold", color="#1E293B", va="top")
        ax_bg.text(x + 0.012, card_y + 0.098, c["microbes"], fontsize=10.0, style="italic", color="#0F172A", va="top", linespacing=1.35)
        ax_bg.text(x + 0.012, card_y + 0.035, c["other"], fontsize=9.0, color="#64748B", va="top")

    # Figure Legend Box at bottom
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (0.03, 0.035),
            0.94,
            0.135,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#FFFFFF",
            edgecolor="#94A3B8",
            linewidth=1.2,
        )
    )
    legend_lines = [
        "Figure Legend: Chemical structures, Fe(III)-chelating ligand classes, and microbial producers of the only three",
        "microbe-associated entries among the 48 compounds tested in SIDERITE's experimental Chrome Azurol S (CAS) assay (Table S7; He et al., iMeta 2024).",
        "• (A) Gallic acid (#5) and (C) 3,4,5-trihydroxybenzaldehyde (#21) contain trihydroxy-catecholate (pyrogallol) ligand motifs;",
        "  (B) xanthurenic acid (#10) contains an 8-hydroxyquinoline chelating core.",
        "• All three test CAS-positive in vitro, yet none are exclusively bacterial siderophores (40/48 entries in Table S7 are plant polyphenols).",
    ]
    ax_bg.text(0.042, 0.152, "\n".join(legend_lines), fontsize=9.8, color="#1E293B", va="top", linespacing=1.42)

    png_path = OUT_DIR / "table_s7_microbial_slide.png"
    pdf_path = OUT_DIR / "table_s7_microbial_slide.pdf"
    fig.savefig(png_path, dpi=150)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")

    pptx_path = OUT_DIR / "table_s7_microbial_slide.pptx"
    build_editable_pptx(cards, pptx_path)
    print(f"Saved editable PPTX: {pptx_path}")


def build_editable_pptx(cards: list[dict], out_path: Path) -> None:
    """Create a fully editable 16:9 PowerPoint slide with native shapes, text boxes, and PNG structures."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Slide background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)

    # Dark header banner
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    header.fill.solid()
    header.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    header.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.10), Inches(12.5), Inches(0.50))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SIDERITE Table S7: Microbial CAS-Assay Compounds & Ligand Motifs"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    sub_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.58), Inches(12.5), Inches(0.36))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = "Only 3 of 48 experimentally tested compounds have microbial producers (3 bacterial species + 1 yeast; 0 exclusively bacterial siderophores)"
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 3 editable cards
    card_w = Inches(3.95)
    card_h = Inches(4.72)
    card_y = Inches(1.22)
    xs = [Inches(0.40), Inches(4.69), Inches(8.98)]

    for idx, c in enumerate(cards):
        x = xs[idx]
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, card_y, card_w, card_h)
        card.adjustments[0] = 0.04
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        card.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        card.line.width = Pt(1.25)

        # Title + subtitle
        tbox = slide.shapes.add_textbox(x + Inches(0.16), card_y + Inches(0.12), card_w - Inches(0.32), Inches(0.62))
        ttf = tbox.text_frame
        ttf.word_wrap = True
        tp1 = ttf.paragraphs[0]
        tp1.text = c["title"]
        tp1.font.size = Pt(15.5)
        tp1.font.bold = True
        tp1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        tp2 = ttf.add_paragraph()
        tp2.text = c["subtitle"]
        tp2.font.size = Pt(11)
        tp2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

        # Ligand badge
        is_cat = "Catecholate" in c["ligand"]
        badge = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            x + Inches(0.16),
            card_y + Inches(0.78),
            card_w - Inches(0.32),
            Inches(0.34),
        )
        badge.adjustments[0] = 0.25
        badge.fill.solid()
        badge.fill.fore_color.rgb = RGBColor(0xFE, 0xF3, 0xC7) if is_cat else RGBColor(0xE0, 0xF2, 0xFE)
        badge.line.color.rgb = RGBColor(0xD9, 0x77, 0x06) if is_cat else RGBColor(0x02, 0x84, 0xC7)
        badge.line.width = Pt(1.0)
        btf = badge.text_frame
        btf.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp = btf.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        bp.text = f"Ligand: {c['ligand']}"
        bp.font.size = Pt(11.5)
        bp.font.bold = True
        bp.font.color.rgb = RGBColor(0x92, 0x40, 0x0E) if is_cat else RGBColor(0x07, 0x59, 0x85)

        # Molecule PNG (exact downloaded structure with original frame)
        img_path = STRUCT_DIR / "downloaded_exact" / f"{c['stem']}.png"
        slide.shapes.add_picture(str(img_path), x + Inches(0.28), card_y + Inches(1.20), width=Inches(3.38))

        # Divider line
        div = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, x + Inches(0.16), card_y + Inches(3.64), card_w - Inches(0.32), Inches(0.015)
        )
        div.fill.solid()
        div.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
        div.line.fill.background()

        # Producer text box
        pbox = slide.shapes.add_textbox(x + Inches(0.16), card_y + Inches(3.72), card_w - Inches(0.32), Inches(0.92))
        ptf = pbox.text_frame
        ptf.word_wrap = True
        pp0 = ptf.paragraphs[0]
        pp0.text = "Microbial Producer(s):"
        pp0.font.size = Pt(11)
        pp0.font.bold = True
        pp0.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

        for line in c["microbes"].split("\n"):
            pm = ptf.add_paragraph()
            pm.text = line
            pm.font.size = Pt(11)
            pm.font.italic = True
            pm.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        po = ptf.add_paragraph()
        po.text = c["other"]
        po.font.size = Pt(9.5)
        po.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # Bottom Figure Legend box
    leg_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.40), Inches(6.10), Inches(12.53), Inches(1.18)
    )
    leg_box.adjustments[0] = 0.08
    leg_box.fill.solid()
    leg_box.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    leg_box.line.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    leg_box.line.width = Pt(1.0)

    ltf = leg_box.text_frame
    ltf.word_wrap = True
    ltf.margin_left = Inches(0.18)
    ltf.margin_right = Inches(0.18)
    ltf.margin_top = Inches(0.08)
    ltf.margin_bottom = Inches(0.08)

    lp0 = ltf.paragraphs[0]
    lp0.alignment = PP_ALIGN.LEFT
    lp0.text = (
        "Figure Legend: Chemical structures, Fe(III)-chelating ligand classes, and microbial producers "
        "of the only three microbe-associated entries among the 48 compounds tested in SIDERITE's experimental Chrome Azurol S "
        "(CAS) assay (Table S7; He et al., iMeta 2024)."
    )
    lp0.font.size = Pt(10.5)
    lp0.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    lp1 = ltf.add_paragraph()
    lp1.alignment = PP_ALIGN.LEFT
    lp1.text = (
        "• (A) Gallic acid (#5) and (C) 3,4,5-trihydroxybenzaldehyde (#21) contain trihydroxy-catecholate (pyrogallol) "
        "ligand motifs; (B) xanthurenic acid (#10) contains an 8-hydroxyquinoline chelating core."
    )
    lp1.font.size = Pt(10.5)
    lp1.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    lp2 = ltf.add_paragraph()
    lp2.alignment = PP_ALIGN.LEFT
    lp2.text = (
        "• All three test CAS-positive in vitro, yet none are exclusively bacterial siderophores "
        "(40/48 entries in Table S7 are plant polyphenols)."
    )
    lp2.font.size = Pt(10.5)
    lp2.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    prs.save(out_path)



def build_editable_pptx(cards: list[dict], out_path: Path) -> None:
    """Create a fully editable 16:9 PowerPoint slide with native shapes, text boxes, and PNG structures."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Slide background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(0xF8, 0xFA, 0xFC)

    # Dark header banner
    header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    header.fill.solid()
    header.fill.fore_color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    header.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.10), Inches(12.5), Inches(0.50))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SIDERITE Table S7: Microbial CAS-Assay Compounds & Ligand Motifs"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    sub_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.58), Inches(12.5), Inches(0.36))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = "Only 3 of 48 experimentally tested compounds have microbial producers (3 bacterial species + 1 yeast; 0 exclusively bacterial siderophores)"
    sp.font.size = Pt(12.5)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # 3 editable cards
    card_w = Inches(3.95)
    card_h = Inches(4.72)
    card_y = Inches(1.22)
    xs = [Inches(0.40), Inches(4.69), Inches(8.98)]

    for idx, c in enumerate(cards):
        x = xs[idx]
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, card_y, card_w, card_h)
        card.adjustments[0] = 0.04
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        card.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        card.line.width = Pt(1.25)

        # Title + subtitle
        tbox = slide.shapes.add_textbox(x + Inches(0.16), card_y + Inches(0.12), card_w - Inches(0.32), Inches(0.62))
        ttf = tbox.text_frame
        ttf.word_wrap = True
        tp1 = ttf.paragraphs[0]
        tp1.text = c["title"]
        tp1.font.size = Pt(15.5)
        tp1.font.bold = True
        tp1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        tp2 = ttf.add_paragraph()
        tp2.text = c["subtitle"]
        tp2.font.size = Pt(11)
        tp2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

        # Ligand badge
        is_cat = "Catecholate" in c["ligand"]
        badge = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            x + Inches(0.16),
            card_y + Inches(0.78),
            card_w - Inches(0.32),
            Inches(0.34),
        )
        badge.adjustments[0] = 0.25
        badge.fill.solid()
        badge.fill.fore_color.rgb = RGBColor(0xFE, 0xF3, 0xC7) if is_cat else RGBColor(0xE0, 0xF2, 0xFE)
        badge.line.color.rgb = RGBColor(0xD9, 0x77, 0x06) if is_cat else RGBColor(0x02, 0x84, 0xC7)
        badge.line.width = Pt(1.0)
        btf = badge.text_frame
        btf.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp = btf.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        bp.text = f"Ligand: {c['ligand']}"
        bp.font.size = Pt(11.5)
        bp.font.bold = True
        bp.font.color.rgb = RGBColor(0x92, 0x40, 0x0E) if is_cat else RGBColor(0x07, 0x59, 0x85)

        # Molecule PNG (exact downloaded structure with original frame)
        img_path = STRUCT_DIR / "downloaded_exact" / f"{c['stem']}.png"
        slide.shapes.add_picture(str(img_path), x + Inches(0.28), card_y + Inches(1.20), width=Inches(3.38))

        # Divider line
        div = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, x + Inches(0.16), card_y + Inches(3.64), card_w - Inches(0.32), Inches(0.015)
        )
        div.fill.solid()
        div.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
        div.line.fill.background()

        # Producer text box
        pbox = slide.shapes.add_textbox(x + Inches(0.16), card_y + Inches(3.72), card_w - Inches(0.32), Inches(0.92))
        ptf = pbox.text_frame
        ptf.word_wrap = True
        pp0 = ptf.paragraphs[0]
        pp0.text = "Microbial Producer(s):"
        pp0.font.size = Pt(11)
        pp0.font.bold = True
        pp0.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

        for line in c["microbes"].split("\n"):
            pm = ptf.add_paragraph()
            pm.text = line
            pm.font.size = Pt(11)
            pm.font.italic = True
            pm.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        po = ptf.add_paragraph()
        po.text = c["other"]
        po.font.size = Pt(9.5)
        po.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # Bottom Figure Legend box
    leg_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.40), Inches(6.10), Inches(12.53), Inches(1.18)
    )
    leg_box.adjustments[0] = 0.08
    leg_box.fill.solid()
    leg_box.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    leg_box.line.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    leg_box.line.width = Pt(1.0)

    ltf = leg_box.text_frame
    ltf.word_wrap = True
    ltf.margin_left = Inches(0.18)
    ltf.margin_right = Inches(0.18)
    ltf.margin_top = Inches(0.08)
    ltf.margin_bottom = Inches(0.08)

    lp0 = ltf.paragraphs[0]
    lp0.text = (
        "Figure Legend: Chemical structures, Fe(III)-chelating ligand classes, and microbial producers "
        "of the only three microbe-associated entries among the 48 compounds tested in SIDERITE's experimental Chrome Azurol S "
        "(CAS) assay (Table S7; He et al., iMeta 2024)."
    )
    lp0.font.size = Pt(10.5)
    lp0.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    lp1 = ltf.add_paragraph()
    lp1.text = (
        "• (A) Gallic acid (#5) and (C) 3,4,5-trihydroxybenzaldehyde (#21) contain trihydroxy-catecholate (pyrogallol) "
        "ligand motifs; (B) xanthurenic acid (#10) contains an 8-hydroxyquinoline chelating core."
    )
    lp1.font.size = Pt(10.5)
    lp1.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    lp2 = ltf.add_paragraph()
    lp2.text = (
        "• All three test CAS-positive in vitro, yet none are exclusively bacterial siderophores "
        "(40/48 entries in Table S7 are plant polyphenols)."
    )
    lp2.font.size = Pt(10.5)
    lp2.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    prs.save(out_path)


if __name__ == "__main__":
    main()
