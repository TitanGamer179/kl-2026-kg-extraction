"""Build the 10-minute Final Presentation PowerPoint deck from real experimental results."""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "ollama_mistral-7b-instruct"
SIG_DIR = ROOT / "results" / "ollama_mistral-7b-instruct_sig"
FIX_DIR = ROOT / "results" / "ollama_mistral-7b-instruct_fixed"
FIG_DIR = RES_DIR / "figures"
OUT_PATH = ROOT / "presentation" / "KL_Final_Presentation.pptx"

# Palette: Academic UC Navy + Teal + Slate + Warm Accent
NAVY = RGBColor(16, 39, 76)
TEAL = RGBColor(0, 128, 128)
ACCENT = RGBColor(217, 95, 2)
DARK = RGBColor(33, 37, 41)
MUTED = RGBColor(95, 107, 122)
LIGHT_BG = RGBColor(246, 248, 251)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(236, 242, 249)
GREEN = RGBColor(27, 122, 68)


def _set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str = "", slide_num: int = 0):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.16), Inches(11.5), Inches(0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.66), Inches(11.5), Inches(0.32))
        p2 = tb2.text_frame.paragraphs[0]
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(196, 214, 235)

    if slide_num > 0:
        ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(12.1), Inches(0.3))
        pf = ft.text_frame.paragraphs[0]
        pf.text = f"KL 2026/27 — Daniel Ribeiro & Tiago Durães  |  Slide {slide_num}"
        pf.alignment = PP_ALIGN.RIGHT
        pf.font.name = "Calibri"
        pf.font.size = Pt(10)
        pf.font.color.rgb = MUTED


def _add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size=15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"▸ {lead}: " if lead else "▸ "
        r1.font.name = "Calibri"
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = "Calibri"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK


def _add_card(slide, left, top, width, height, title, big_val, sub, border_color=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = border_color
    box.line.width = Pt(2)

    tb = slide.shapes.add_textbox(Inches(left + 0.15), Inches(top + 0.12), Inches(width - 0.3), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Calibri"
    p0.font.size = Pt(12)
    p0.font.bold = True
    p0.font.color.rgb = MUTED

    p1 = tf.add_paragraph()
    p1.text = big_val
    p1.font.name = "Calibri"
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = border_color

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.name = "Calibri"
    p2.font.size = Pt(11)
    p2.font.color.rgb = DARK


def _add_table(slide, left, top, width, height, headers, rows, font_size=11.5, highlight_rows=()):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = table_shape.table
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            if r_idx in highlight_rows:
                cell.fill.fore_color.rgb = RGBColor(225, 244, 240)
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 0 else ROW_ALT
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.bold = (c == 0 or r_idx in highlight_rows)
            p.font.color.rgb = DARK


def _notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def build():
    m = json.loads((RES_DIR / "metrics_test.json").read_text(encoding="utf-8"))
    sp = json.loads((RES_DIR / "kg_E4_test_sparql_report.json").read_text(encoding="utf-8"))
    sig = json.loads((SIG_DIR / "ablation_test.json").read_text(encoding="utf-8")) if (SIG_DIR / "ablation_test.json").exists() else None
    fix = json.loads((FIX_DIR / "ablation_test.json").read_text(encoding="utf-8")) if (FIX_DIR / "ablation_test.json").exists() else None

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---- Slide 1: Cover ----
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.7), Inches(13.333), Inches(0.12))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11.5), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Extração Automática de Conhecimento em RDF com LLMs,\nValidação Semântica SHACL e Filtragem por Incerteza"
    p.font.name = "Calibri"
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(20)
    p2.text = "Avaliação experimental reprodutível no benchmark CoNLL04 com Mistral-7B-Instruct local"
    p2.font.name = "Calibri"
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(173, 216, 230)

    tb2 = s1.shapes.add_textbox(Inches(0.9), Inches(6.0), Inches(11.5), Inches(1.1))
    tf2 = tb2.text_frame
    pa = tf2.paragraphs[0]
    pa.text = "Daniel Ribeiro & Tiago Durães   |   Mestrado em Engenharia Informática — UC / DEI"
    pa.font.name = "Calibri"
    pa.font.size = Pt(16)
    pa.font.bold = True
    pa.font.color.rgb = WHITE
    pb = tf2.add_paragraph()
    pb.text = "Knowledge and Language (KL) 2026/2027   •   Prof. Eliezer de Souza da Silva & Bruno Ferreira"
    pb.font.name = "Calibri"
    pb.font.size = Pt(13)
    pb.font.color.rgb = RGBColor(196, 214, 235)
    _notes(s1, "[Daniel — 0:30] Apresentar título, equipa e motivação em 30 segundos: juntar LLMs, validação simbólica SHACL e incerteza na construção de grafos RDF.")

    # ---- Slide 2: Problem & Research Question ----
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, LIGHT_BG)
    _add_header(s2, "1. Problema, Questão de Investigação e Ligação a KL", "Porque é que extração direta com LLMs não chega?", 2)

    qbox = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(1.35), Inches(12.1), Inches(1.15))
    qbox.fill.solid()
    qbox.fill.fore_color.rgb = RGBColor(232, 245, 245)
    qbox.line.color.rgb = TEAL
    qbox.line.width = Pt(2)
    qtf = qbox.text_frame
    qtf.word_wrap = True
    qp = qtf.paragraphs[0]
    qp.text = "Questão de Investigação: Em que medida a validação semântica (SHACL) e a estimativa de incerteza aumentam a fiabilidade dos triplos RDF produzidos por um LLM, e qual o impacto na cobertura e no custo?"
    qp.font.name = "Calibri"
    qp.font.size = Pt(17)
    qp.font.bold = True
    qp.font.color.rgb = NAVY

    _add_bullets(s2, 0.6, 2.75, 6.2, 4.1, [
        ("Alucinação de esquema", "LLMs inventam predicados (28,1% em zero-shot) e violam domínios/alcances (26,9%)."),
        ("Alucinação paramétrica", "Projetam factos do mundo real não presentes na frase (ex.: Kennedy Live_In U.S.)."),
        ("Lacuna na literatura", "Zhao (2024), LLMs4OL (2023), LM-KBC (2022), Agrawal (2024) e GCR (2025) raramente isolam SHACL + incerteza + suporte léxico no mesmo protocolo."),
        ("Três pilares acoplados", "PLN (LLM zero/few-shot) + Simbólico (RDF/OWL/schema.org + SHACL) + Incerteza (amostragem, ECE/AUROC, decisão por limiar τ)."),
    ], font_size=14.5)

    _add_card(s2, 7.2, 2.8, 2.6, 1.8, "CORPUS CoNLL04", "1 441", "frases (922 / 231 / 288)\n1 994 triplos gold (0 viol. SHACL)", NAVY)
    _add_card(s2, 10.1, 2.8, 2.6, 1.8, "MODELO LOCAL", "Mistral-7B", "Instruct-v0.3 (GGUF Q4)\nRTX 5070 8 GB • 4 497 chamadas", TEAL)
    _add_card(s2, 7.2, 4.9, 5.5, 1.8, "RIGOR METODOLÓGICO", "Zero Leakage + Bootstrap", "Few-shot só do train • τ afinado só no dev\nBootstrap emparelhado B=1000 • 10/10 testes", ACCENT)
    _notes(s2, "[Daniel — 1:00] Explicar o problema e a questão de investigação. Salientar que o gold CoNLL04 foi auditado: 0 violações SHACL e 0 entidades não suportadas nos 1994 triplos.")

    # ---- Slide 3: Pipeline & Ontology/SHACL ----
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, LIGHT_BG)
    _add_header(s3, "2. Arquitetura, Ontologia RDF e Validação SHACL", "Acoplamento entre extração neuronal, validação em mundo fechado e incerteza", 3)

    steps = [
        ("CoNLL04\n(288 teste)", NAVY),
        ("Prompt\nZero / Few kNN", TEAL),
        ("Mistral-7B\n(T=0 / 5×T=0.7)", NAVY),
        ("JSON Parser +\nNormalização", TEAL),
        ("pySHACL\n(CWA, 4 regras)", ACCENT),
        ("Filtro τ / Supp.\n+ KG RDF", GREEN),
    ]
    for i, (lbl, col) in enumerate(steps):
        x = 0.5 + i * 2.1
        b = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.35), Inches(1.85), Inches(0.95))
        b.fill.solid()
        b.fill.fore_color.rgb = col
        b.line.fill.background()
        p = b.text_frame.paragraphs[0]
        p.text = lbl
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Calibri"
        p.font.size = Pt(12.5)
        p.font.bold = True
        p.font.color.rgb = WHITE

    _add_bullets(s3, 0.6, 2.6, 5.9, 4.3, [
        ("Vocabulário RDF/OWL", "4 classes disjuntas (owl:disjointWith) + 5 propriedades alinhadas com schema.org (worksFor, homeLocation, location, containedInPlace)."),
        ("SHACL vs. RDFS/OWL", "RDFS segue Open-World Assumption (infere tipos em falta). SHACL aplica Closed-World Validation (inference='none') para rejeitar erros."),
        ("4 Regras SHACL/SPARQL", "Domínio, alcance, NoSelfRelationShape (s≠o) e TypeClashShape (entidade com >1 tipo na frase)."),
        ("Verificação & KG Global", "Cross-check pySHACL == validate_reference (60 grafos). URIs desambiguados por classe (entity/<Type>/<slug>) garantem conforms=True global."),
    ], font_size=14)

    _add_table(s3, 6.8, 2.6, 5.9, 3.6,
               ["Config.", "Descrição"],
               [
                   ["E1", "Zero-shot greedy (T=0), sem validação"],
                   ["E2", "Few-shot TF-IDF kNN (k=8 do train, T=0)"],
                   ["E3", "E2 + validação pySHACL (remove violações)"],
                   ["E4", "5× amostras (T=0.7) → SHACL → freq. ≥ τ"],
                   ["E1+SHACL / A1", "Ablações: SHACL em zero; incerteza sem SHACL"],
                   ["A2 / A3", "Ablações: E3 e E4 + filtro léxico de suporte"],
                   ["--sig / --fixed", "Ablações prompt: assinaturas formais; exemplos fixos"],
               ], font_size=12, highlight_rows=(2, 3))
    _notes(s3, "[Daniel — 1:30] Explicar o pipeline ponta a ponta e porque usamos SHACL (CWA) em vez de RDFS (OWA). Mencionar o cross-check pySHACL vs referência Python e a desambiguação de URIs por classe no export global.")

    # ---- Slide 4: Main Results ----
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, LIGHT_BG)
    _add_header(s4, "3. Resultados Principais — Mistral-7B-Instruct (CoNLL04 test)", "Ganhos estatisticamente significativos com SHACL e suporte textual", 4)

    cfg_order = [
        ("E1 zero-shot", "E1 zero-shot"),
        ("E1+SHACL (abl.)", "E1+SHACL"),
        ("E2 few-shot", "E2 few-shot kNN"),
        ("E3 few-shot+SHACL", "E3 + SHACL"),
        ("A1 few-shot+uncertainty (abl.)", "A1 só incerteza"),
        ("E4 E3+uncertainty", "E4 SHACL+incert."),
        ("A2 E3+support (abl.)", "A2 E3+suporte"),
        ("A3 E4+support (abl.)", "A3 E4+suporte"),
    ]
    rows = []
    for k, short in cfg_order:
        r = m[k]
        rows.append([
            short,
            f"{r['precision']:.3f}", f"{r['recall']:.3f}",
            f"{r['f1']:.3f} [{r['f1_ci95'][0]:.2f},{r['f1_ci95'][1]:.2f}]",
            f"{r['relaxed_f1']:.3f}", f"{r['unsupported_rate']*100:.1f}%",
            f"{r['cost']['llm_seconds']:.0f}s / {r['cost']['shacl_seconds']:.1f}s",
        ])
    _add_table(s4, 0.5, 1.3, 12.3, 3.3,
               ["Configuração", "P", "R", "F1 [IC 95%]", "Rel. F1", "Unsupp.", "LLM / SHACL"],
               rows, font_size=11.5, highlight_rows=(3, 6, 7))

    _add_card(s4, 0.5, 4.9, 2.9, 1.9, "FEW-SHOT (E2 − E1)", "+29,1 pp F1", "IC [+0.237, +0.348]\nInv. JSON: 0,7% → 0,0%", NAVY)
    _add_card(s4, 3.63, 4.9, 2.9, 1.9, "SHACL (E3 − E2)", "+8,0 pp Prec.", "+2,9 pp F1 [+0.019, +0.040]\n40 FPs fora, só 1 TP perdido (11,6s)", TEAL)
    _add_card(s4, 6.76, 4.9, 2.9, 1.9, "SHACL > SÓ INCERT.", "+2,8 pp F1", "E4 − A1: [+0.009, +0.046]\nIncerteza não substitui SHACL", ACCENT)
    _add_card(s4, 9.9, 4.9, 2.9, 1.9, "SUPORTE (A3 − E4)", "F1 = 0,599", "+1,8 pp F1 [+0.010, +0.028]\n0% não suportado, 0 Recall perdido", GREEN)
    _notes(s4, "[Tiago — 1:30] Percorrer a tabela principal com foco nas diferenças emparelhadas: few-shot dá o maior salto, SHACL é quase grátis (11.6s) e altamente significativo, E4 empata com E3 em max-F1 mas vence A1, e suporte textual leva A3 a 0.599 F1 (0.662 relaxado).")

    # ---- Slide 5: Per-Relation & Prompt Ablations ----
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, LIGHT_BG)
    _add_header(s5, "4. Desempenho por Relação e Ablações de Prompt", "Assinaturas formais no prompt tornam o SHACL redundante? Quanto ajuda o kNN?", 5)

    s5.shapes.add_picture(str(FIG_DIR / "per_relation_test.png"), Inches(0.5), Inches(1.35), width=Inches(6.2))

    abl_rows = []
    if sig:
        for k_src, lbl in [
            ("base E1 zero", "Base E1 zero"),
            ("sig E1 zero", "+Signature E1"),
            ("sig E1 zero+SHACL", "+Signature E1+SHACL"),
            ("base E2 few", "Base E2 kNN"),
            ("sig E2 few", "+Signature E2 kNN"),
            ("sig E2 few+SHACL", "+Signature E2+SHACL"),
        ]:
            if k_src in sig["configs"]:
                r = sig["configs"][k_src]
                vr = f"{r['shacl_violation_rate']*100:.1f}%" if "shacl_violation_rate" in r else "—"
                abl_rows.append([lbl, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", vr])
    if fix:
        for k_src, lbl in [("fixed E2 few", "Fixed-shot E2"), ("fixed E2 few+SHACL", "Fixed-shot E2+SHACL")]:
            if k_src in fix["configs"]:
                r = fix["configs"][k_src]
                vr = f"{r['shacl_violation_rate']*100:.1f}%" if "shacl_violation_rate" in r else "—"
                abl_rows.append([lbl, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", vr])
    if abl_rows:
        _add_table(s5, 6.95, 1.35, 5.85, 3.65,
                   ["Ablação (test)", "P", "R", "F1", "Viol."],
                   abl_rows, font_size=11, highlight_rows=(5, 7) if len(abl_rows) >= 8 else ())

    _add_bullets(s5, 6.95, 5.15, 5.85, 1.85, [
        ("Por relação (E3)", "Kill (F1=0,819, P=0,944) e Live_In (0,674) dominam; Work_For ganha +18,9 pp em P com SHACL."),
        ("Prompt vs. SHACL", "Assinaturas explícitas no prompt NÃO eliminam violações — SHACL continua a dar ganhos reais."),
        ("kNN vs. Fixed", "Seleção dinâmica TF-IDF kNN supera exemplos fixos em F1 e cobertura."),
    ], font_size=12.5)
    _notes(s5, "[Tiago — 1:15] Mostrar o gráfico por relação (Work_For tem o maior salto com SHACL) e a tabela das ablações reais de prompt (--signature e --shots fixed). Destacar que colocar assinaturas no prompt não substitui validação simbólica externa.")

    # ---- Slide 6: Precision-Coverage & Calibration ----
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, LIGHT_BG)
    _add_header(s6, "5. Incerteza: Trade-off Precisão–Cobertura e Calibração", "E4 domina A1 em Pareto, mas revela sobreconfiança sistemática", 6)

    s6.shapes.add_picture(str(FIG_DIR / "precision_coverage_test.png"), Inches(0.45), Inches(1.3), width=Inches(6.2))
    s6.shapes.add_picture(str(FIG_DIR / "reliability_test.png"), Inches(6.85), Inches(1.3), width=Inches(5.85))

    _add_bullets(s6, 0.55, 5.85, 12.2, 1.25, [
        ("Controlo de risco", "E4 domina A1 em todos os τ e atinge P=81,1% (R=35,0%, 175 triplos) em τ=1,0 (+12,6 pp sobre E3)."),
        ("Sobreconfiança (ECE=0,135)", "Em score=1,0 (5/5 runs), 18,9% são erros consistentes → frequência ≠ probabilidade de verdade, mas AUROC=0,762 ordena bem."),
    ], font_size=13)
    _notes(s6, "[Tiago — 1:15] Explicar ambos os gráficos. Preparar a resposta de ouro se perguntarem porque AUROC de A1 (0.806) > E4 (0.762): A1 inclui 179 FPs óbvios de score 0.2 que SHACL já removeu; E4 fica com erros mais difíceis mas melhora sempre P-R e ECE.")

    # ---- Slide 7: Sample-Budget Sensitivity ----
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, LIGHT_BG)
    _add_header(s7, "6. Sensibilidade ao Número de Amostras (M = 1..5) e Custo", "Quantas amostras compensam o custo de inferência 5× superior?", 7)

    s7.shapes.add_picture(str(FIG_DIR / "sensitivity_samples_test.png"), Inches(0.55), Inches(1.35), width=Inches(8.1))

    _add_bullets(s7, 8.85, 1.45, 4.0, 5.2, [
        ("F1 satura cedo", "E4 F1 já estabiliza em M=2–3 (0,585 / 0,584) por 40–60% do custo de M=5."),
        ("Ranking melhora sempre", "AUROC sobe monotonicamente: 0,500 → 0,683 → 0,729 → 0,747 → 0,762."),
        ("Calibração melhora", "ECE cai de 0,343 (M=1) para 0,135 (M=5), com maior ganho até M=3."),
        ("Regra prática", "Orçamento apertado → E3+suporte (1× LLM + 11,6s SHACL). Alta precisão → E4 com M=3–5 e τ≥0,8."),
    ], font_size=14)
    _notes(s7, "[Daniel — 0:50] Mostrar o trade-off de custo computacional. M=3 já captura a maioria do ganho de AUROC e ECE, enquanto para F1 puro E3+suporte (1 passo LLM) domina em eficiência.")

    # ---- Slide 8: Error Analysis ----
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, LIGHT_BG)
    _add_header(s8, "7. Análise de Erros: Quantitativa e Exemplos Reais", "O que o SHACL e o suporte textual apanham — e o que permanece difícil", 8)

    s8.shapes.add_picture(str(FIG_DIR / "error_breakdown_test.png"), Inches(0.45), Inches(1.35), width=Inches(6.3))

    _add_bullets(s8, 6.95, 1.4, 5.85, 5.4, [
        ("SHACL limpa erros de esquema", "E2→E3: wrong_relation 9→1, spurious 82→57, unsupported 20→14, wrong_direction 3→2 (só +1 FN)."),
        ("Exemplo SHACL (test-0007)", "\"Anastas Mikoyan, then Soviet first deputy premier...\" → E2 gerou (Mikoyan, Work_For, Soviet:Location) → rejeitado por alcance."),
        ("Alucinação paramétrica (test-0006)", "\"President Kennedy's naval blockade...\" → LLM extraiu (Kennedy, Live_In, U.S.) sem 'U.S.' no texto → eliminado por A2/A3."),
        ("Erros de fronteira (test-0000/16)", "\"Arab east Jerusalem\" vs. \"Jerusalem\" e \"Moscow's Bolshoi Ballet\" vs. \"Bolshoi Ballet\" → explica +5,6 a +6,3 pp no F1 relaxado."),
    ], font_size=13.5)
    _notes(s8, "[Daniel — 1:00] Apontar a barra empilhada de FPs e contar os 3 casos reais do dataset de teste. Liga perfeitamente a análise quantitativa à qualitativa.")

    # ---- Slide 9: Exported RDF KG & SPARQL ----
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, LIGHT_BG)
    _add_header(s9, "8. Grafo RDF Exportado e Consultas SPARQL", "Do texto não estruturado a um KG conforme com proveniência e consultas multi-hop", 9)

    _add_card(s9, 0.55, 1.35, 2.8, 1.45, "GRAFO FINAL (E4)", f"{sp['total_rdf_triples']:,}".replace(",", " "), "triplos RDF (Turtle)\npySHACL conforms=True", NAVY)
    _add_card(s9, 3.6, 1.35, 2.8, 1.45, "PROVENIÊNCIA", str(sp["n_reified_statements"]), "rdf:Statement reificados\n303 relações únicas", TEAL)
    _add_card(s9, 6.65, 1.35, 2.8, 1.45, "MULTI-HOP SPARQL", str(sp["multihop_work_for_org_based_in"]["count"]), "caminhos Person→Org→Loc\n+ 1 cadeia Loc→Loc→Loc", ACCENT)
    _add_card(s9, 9.7, 1.35, 3.05, 1.45, "SCHEMA.ORG", f"{len(sp['schema_org_alignments'])} alinhamentos", "Person, Org, Place +\n4 propriedades padrão", GREEN)

    code_box = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(3.05), Inches(6.2), Inches(3.8))
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = RGBColor(26, 32, 44)
    code_box.line.fill.background()
    ctf = code_box.text_frame
    ctf.word_wrap = True
    cp = ctf.paragraphs[0]
    cp.text = (
        "# Exemplo real em kg_E4_test.ttl (Turtle)\n"
        "<ex:stmt/104> a rdf:Statement ;\n"
        "    ex:confidence 1.0 ; ex:sourceSentence \"test-0093\" ;\n"
        "    rdf:subject   <ex:entity/Person/mike_ferris> ;\n"
        "    rdf:predicate ex:workFor ;\n"
        "    rdf:object    <ex:entity/Organization/forest_service> .\n\n"
        "# Consulta SPARQL multi-hop\n"
        "SELECT DISTINCT ?pLabel ?oLabel ?lLabel WHERE {\n"
        "  ?p ex:workFor ?o . ?o ex:orgBasedIn ?l .\n"
        "  ?p rdfs:label ?pLabel . ?o rdfs:label ?oLabel .\n"
        "  ?l rdfs:label ?lLabel . }"
    )
    cp.font.name = "Consolas"
    cp.font.size = Pt(10.5)
    cp.font.color.rgb = RGBColor(226, 232, 240)

    _add_bullets(s9, 7.0, 3.1, 5.75, 3.75, [
        ("Exemplos multi-hop reais", "Kenneth Starr → U.S. Circuit Court of Appeals → District of Columbia; Ernesto Zedillo → PRI → Mexico; Wyatt McCauley → CH2M Hill → Denver."),
        ("Cadeia transitiva", "stock exchange district → Valparaiso → Chile."),
        ("Principais hubs", "AP (deg 8), San Martin Department (6), U.S. (6), Kennedy (5), Oswald (5)."),
        ("Observação crítica", "Jeff Widener → AP junta-se a 7 cidades de dateline da AP — evidencia necessidade de qualificação temporal/contexto em KGs noticiosos."),
    ], font_size=13.5)
    _notes(s9, "[Tiago — 1:00] Mostrar o grafo real, explicar 320 statements vs 303 relações únicas e salientar a observação crítica das datelines da AP no join multi-hop.")

    # ---- Slide 10: Conclusions, Limitations & Future Work ----
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, LIGHT_BG)
    _add_header(s10, "9. Conclusões, Limitações e Trabalho Futuro", "Síntese crítica dos resultados e próximos passos", 10)

    _add_bullets(s10, 0.6, 1.4, 6.0, 5.4, [
        ("SHACL é altamente rentável", "+8,0 pp Precisão, +2,9 pp F1 significativo, apenas 1 TP perdido, +11,6 s de CPU — não substituído por assinaturas no prompt nem por amostragem."),
        ("Incerteza = controlo de risco", "Empata F1 em τ=0,4 (5,5× custo), mas atinge 81,1% Precisão em τ=1,0 e Pareto-domina A1; sobreconfiança (ECE=0,135) confirma frequência ≠ probabilidade."),
        ("Suporte textual é ganho livre", "A2/A3 eliminam 100% das alucinações extrínsecas com perda zero de Recall (F1=0,599 / 0,662 relaxado)."),
        ("Reprodutibilidade completa", "Código aberto, 10/10 testes, cache JSONL, KG conforme em pySHACL e divulgação transparente do uso de IA generativa."),
    ], font_size=14)

    _add_bullets(s10, 6.95, 1.4, 5.8, 5.4, [
        ("Limitações honestas", "Apenas 1 família de modelo (Mistral-7B Q4); CoNLL04 só tem 5 relações e 0 frases sem relações; sem resolução de correferência entre aliases (U.S. vs. United States)."),
        ("Trabalho Futuro — Modelos & Dados", "Generalizar para Qwen2.5-7B / Llama-3.1-8B e avaliar em corpora com frases negativas (DocRED / TACRED)."),
        ("Trabalho Futuro — Restrição & Calibração", "Comparar validação pós-extração (SHACL) com descodificação restringida (GCR); calibração pós-hoc (isotonic/Platt) e ligação a Wikidata."),
    ], font_size=14)
    _notes(s10, "[Daniel & Tiago — 1:00] Fechar respondendo diretamente à questão de investigação, assumindo limitações com maturidade científica e abrindo para perguntas.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    print(f"Saved presentation -> {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
