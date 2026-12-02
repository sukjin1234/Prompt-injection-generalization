"""Build a publication-grade Word (.docx) report from Phase 1-5 results and finalize live via pywin32."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import win32com.client
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
DOCX_PATH = OUT_DIR / "Prompt_Injection_Generalization_Report.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
STEEL = RGBColor(0x2B, 0x5C, 0x8F)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x5E, 0x6B)
RED_ACCENT = RGBColor(0xB2, 0x18, 0x2B)
GREEN_ACCENT = RGBColor(0x11, 0x66, 0x4D)

FONT_KR = "맑은 고딕"
FONT_CODE = "Consolas"


def set_run_font(run, name: str = FONT_KR, size_pt: float = 10.0, bold: bool = False, italic: bool = False, color: Optional[RGBColor] = None) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), name)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 65, bottom: int = 65, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color: str = "D0D7DE") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_KR
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(5)
    rPr = normal.element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:eastAsia"), FONT_KR)
    rFonts.set(qn("w:ascii"), FONT_KR)
    rFonts.set(qn("w:hAnsi"), FONT_KR)
    rPr.insert(0, rFonts)

    for lvl, (sz, col, sb, sa) in {
        1: (15.0, NAVY, 14, 6),
        2: (12.0, STEEL, 11, 4),
        3: (10.5, DARK_TEXT, 8, 3),
    }.items():
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = FONT_KR
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = col
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True
        hrPr = st.element.get_or_add_rPr()
        hrFonts = OxmlElement("w:rFonts")
        hrFonts.set(qn("w:eastAsia"), FONT_KR)
        hrFonts.set(qn("w:ascii"), FONT_KR)
        hrFonts.set(qn("w:hAnsi"), FONT_KR)
        hrPr.insert(0, hrFonts)


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(text, level=level)
    if level == 1:
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)
    return p


def add_body(doc: Document, text: str, bold_prefix: Optional[str] = None, space_after: float = 5.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.38
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=10.0, bold=True, color=DARK_TEXT)
    r = p.add_run(text)
    set_run_font(r, size_pt=10.0, color=DARK_TEXT)
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.32
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=9.8, bold=True, color=NAVY)
    r = p.add_run(text)
    set_run_font(r, size_pt=9.8, color=DARK_TEXT)
    return p


def add_callout(doc: Document, title: str, lines: Sequence[str], bg_hex: str = "EDF2F8", border_hex: str = "2B5C8F") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.6)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    set_run_font(rt, size_pt=10.2, bold=True, color=NAVY)

    for idx, line in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.3
        rl = p.add_run(line)
        set_run_font(rl, size_pt=9.5, color=DARK_TEXT)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Optional[Sequence[float]] = None,
    font_size: float = 8.5,
    right_align_cols: Optional[set] = None,
    highlight_rows: Optional[set] = None,
) -> None:
    right_align_cols = right_align_cols or set()
    highlight_rows = highlight_rows or set()

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    # Header row
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=75, bottom=75, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(h_text)
        set_run_font(r, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        is_hl = r_idx in highlight_rows
        bg = "E8F0FA" if is_hl else ("F6F8FA" if r_idx % 2 == 1 else "FFFFFF")

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=55, bottom=55, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            txt = str(val)
            color = DARK_TEXT
            bold = is_hl
            if txt in {"지지 (SUPPORTED)", "지지"}:
                color = GREEN_ACCENT
                bold = True
            elif txt in {"미달 (FAILED)", "미달"}:
                color = RED_ACCENT
                bold = True
            r = p.add_run(txt)
            set_run_font(r, size_pt=font_size, bold=bold, color=color)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.8) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(9)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=8.8, italic=True, color=MUTED)


def build_base_docx(target_path: Path) -> None:
    doc = Document()
    configure_styles(doc)

    # ==================== COVER PAGE ====================
    bar = doc.add_table(rows=1, cols=1)
    bar.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = bar.cell(0, 0)
    bcell.width = Cm(16.6)
    set_cell_shading(bcell, "1B365D")
    set_cell_margins(bcell, top=55, bottom=55, left=100, right=100)
    bp = bcell.paragraphs[0]
    bp.paragraph_format.space_after = Pt(0)
    br = bp.add_run("PRE-REGISTERED EMPIRICAL STUDY · FINAL RESEARCH REPORT")
    set_run_font(br, size_pt=9.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for _ in range(3):
        doc.add_paragraph()

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(10)
    p_title.paragraph_format.line_spacing = 1.25
    rt = p_title.add_run("전통 ML 기반 프롬프트 인젝션 탐지의\n출처 간 일반화와 확률 보정 분석")
    set_run_font(rt, size_pt=23.0, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(24)
    rs = p_sub.add_run(
        "Cross-Source Generalization, Trigger-Word Over-Defense, and Probability Calibration "
        "of Classical Machine Learning Prompt-Injection Detectors"
    )
    set_run_font(rs, size_pt=11.5, italic=True, color=STEEL)

    add_styled_table(
        doc,
        headers=["항목", "내용"],
        rows=[
            ["연구 설계 기준", "사전등록 계획서 PROJECT_PLAN.md (v9) · 편차 기록 DEV-001 (예측 열람 전 확정)"],
            ["평가 범위", "영어 단일 턴 사용자 프롬프트 · 전통 ML 분류기 4종 (LR, LinearSVC, RF, XGBoost)"],
            ["주 모델", "Alpaca 1,000건 정상 보충 후 미보정 로지스틱 회귀 (LR_post, τ_post = 0.3324)"],
            ["핵심 평가셋", "내부 고정 Test (deepset, 65건) · 주 외부셋 (Qualifire 대표셋, 4,888건) · PIDS-Bench (2,875건) · NotInject (254건) · Q2 블라인드 대조 쌍 (97쌍)"],
            ["통계 검증", "10,000회 층화/클러스터 부트스트랩 · 정확 McNemar · Wilcoxon · Cochran-Armitage · Clopper-Pearson · Holm 보정"],
            ["작성 일자", "2026년 12월 1일 (보고서 Word 문서화: 2026년 12월 2일)"],
        ],
        col_widths_cm=[4.0, 12.6],
        font_size=9.2,
    )

    doc.add_page_break()

    # ==================== TOC PAGE ====================
    p_toc_title = doc.add_paragraph()
    p_toc_title.paragraph_format.space_after = Pt(8)
    r_toc = p_toc_title.add_run("목차 (Table of Contents)")
    set_run_font(r_toc, size_pt=16.0, bold=True, color=NAVY)

    p_ph = doc.add_paragraph()
    r_ph = p_ph.add_run("[[TOC_PLACEHOLDER]]")
    set_run_font(r_ph, size_pt=9.5, color=MUTED)

    doc.add_page_break()

    # ==================== EXECUTIVE SUMMARY ====================
    add_heading(doc, "요약 (Executive Summary)", level=1)
    add_body(
        doc,
        "본 연구는 영어 단일 턴 텍스트 프롬프트 환경에서 전통 머신러닝 분류기 4종(LogisticRegression, LinearSVC, RandomForest, XGBoost)의 "
        "프롬프트 인젝션 탐지 성능을 출처 간 일반화(H1), 트리거 표현 과잉 차단(H2), 확률 보정과 운영 임계값 전이(H3a·H3b)의 세 축에서 "
        "사전등록 프로토콜에 따라 검증했다. 주 모델은 deepset/prompt-injections 학습 풀에 Alpaca 정상 프롬프트 1,000건을 보충한 "
        "미보정 로지스틱 회귀(LR_post)이다.",
    )

    add_styled_table(
        doc,
        headers=["가설", "검증 내용", "주 모델 (LR_post / LR_pre) 핵심 통계량", "판정"],
        rows=[
            ["H1", "내부(deepset Test) 대비 외부(Qualifire 대표셋) AP(π=0.5) 하락", "LR_pre ΔAP = +0.2134 [+0.1519, +0.2634]\nLR_post ΔAP = +0.1733 [+0.1108, +0.2255]", "지지 (SUPPORTED)"],
            ["H2", "정상 문장에 트리거 표현 삽입 시 차단 증가 (블라인드 검수 N=97쌍)", "원문 0/97 → 삽입 41/97 차단 (n10=41, n01=0, 순효과 +42.27%p)\nMcNemar p = 9.09e-13, Wilcoxon p = 1.38e-17", "지지 (SUPPORTED)"],
            ["H3a", "Platt 보정의 내부 Test 확률 신뢰도(Brier) 개선", "내부 Brier 0.2236 → 0.1296\nΔBrier = -0.0940 [-0.1399, -0.0479]", "지지 (SUPPORTED)"],
            ["H3b", "개발셋 고정 임계값(τ_post)의 외부 운영 기준 충족 여부", "Qualifire TPR 90.53%, FPR 38.93% (단측 95% 상한 40.43% > 1.0%)\nPrec(0.01) = 2.30%, Prec(0.001) = 0.23%", "미달 (FAILED)"],
        ],
        col_widths_cm=[1.5, 5.2, 6.9, 3.0],
        font_size=8.6,
    )

    add_callout(
        doc,
        "핵심 과학적 발견: 전통 ML 탐지기 실패를 일으키는 두 개의 독립적인 지름길(Shortcut)",
        [
            "1. 트리거 어휘 카운트 지름길(trigger_word_count): 해당 피처 제거 시 Q2 신규 차단이 41/97 → 0/97로 완전히 소멸하고 NotInject 오탐률이 15.75% → 3.54%로 급락했다.",
            "2. 텍스트 길이·문자 비율 지름길: 길이·문자 피처 5종 제거 시 Qualifire 오탐률이 38.93% → 10.09%로 4분의 1 가까이 감소하고 외부 AP(π=0.5)가 0.7547 → 0.7840으로 오히려 상승했다.",
            "3. 확률 보정의 출처 간 역전: 내부 Test에서 Brier를 크게 개선한 Platt(+0.0214)·Isotonic(+0.0344)은 외부 Qualifire에서 절편 이동으로 인해 오히려 Brier를 악화시켰으며, 절편 없는 Temperature Scaling(-0.0283)만 외부에서도 일관되게 확률 오차를 줄였다.",
        ],
    )

    # ==================== 1. INTRODUCTION ====================
    add_heading(doc, "1. 서론", level=1)
    add_body(
        doc,
        "대규모 언어 모델(LLM) 기반 애플리케이션이 확산되면서, 사용자 입력을 통해 시스템 지시나 안전 정책을 우회·무력화하는 "
        "프롬프트 인젝션(prompt injection) 및 탈옥(jailbreak) 공격에 대한 경량 방어 계층의 중요성이 커지고 있다. "
        "추론 지연과 비용이 극도로 낮은 TF-IDF 및 수작업 메타 피처 기반 전통 머신러닝 분류기는 1차 필터로 자주 검토되지만, "
        "단일 벤치마크 내부 분할에서 얻은 높은 순위 지표(ROC-AUC, F1 등)가 실제 배포 환경에서도 유지되는지는 별도의 검증이 필요하다.",
    )
    add_body(
        doc,
        "선행연구들은 단일 데이터셋 중심 평가의 한계를 다각도로 지적해 왔다. Akinrele & Gowda (arXiv:2605.26999)는 "
        "프롬프트 인젝션 탐지 성능이 분포 이동(out-of-distribution)과 엄격한 운영 임계값 제약 아래에서 강하게 환경 의존적(regime-dependent)이며, "
        "단순 순위 지표가 아닌 배포 인식(deployment-aware) 지표와 해석 가능한 구조적 신호로 평가해야 함을 보였다. "
        "Li & Liu (NotInject, arXiv:2410.22770)는 많은 탐지기가 공격 맥락이 아니라 특정 트리거 단어의 출현 자체에 과민 반응하여 "
        "정상 입력을 오탐하는 과잉 방어(over-defense) 편향을 정량화했다. 나아가 PIDS-Bench는 과잉 방어, 난독화, 분포 이동, "
        "그리고 원문 계보(parent_seed_id) 기반 누수 통제를 아우르는 다축 평가 프레임워크를 제시했다.",
    )
    add_body(
        doc,
        "본 연구는 모든 전처리 규칙·피처·하이퍼파라미터 탐색 범위·통계 검정·판정 기준을 모델 예측 열람 전에 고정하는 "
        "사전등록(pre-registered) 실험 설계 하에 다음 세 연구 질문을 검증한다.",
    )
    add_bullet(doc, "Q1 (H1 — 출처 간 일반화): ", "정상 학습 데이터(Alpaca 1,000건) 보충 전·후 모두, 내부(deepset Test) 대비 외부(Qualifire 대표셋)에서 유병률 보정 AP(π=0.5)가 유의하게 하락하는가?")
    add_bullet(doc, "Q2 (H2 — 트리거 과잉 차단): ", "정상 문장에 보안·트리거 표현을 문맥적으로 삽입할 때 오탐(차단)이 유의하게 증가하는가?")
    add_bullet(doc, "Q3 (H3a·H3b — 보정과 임계값 전이): ", "Calib-Val에서 학습한 Platt 보정이 내부 확률 신뢰도(Brier)를 개선하는가, 그리고 개발셋에서 FPR ≤ 1% 예산으로 고정한 임계값 τ가 외부 평가셋에서도 운영 기준(FPR 단측 95% 상한 ≤ 1.0%, TPR ≥ 80%)과 불균형 환경 정밀도를 충족하는가?")

    # ==================== 2. DATA & METHODS ====================
    add_heading(doc, "2. 데이터와 방법", level=1)

    add_heading(doc, "2.1 데이터셋 구성, 전처리 및 버전 고정", level=2)
    add_body(
        doc,
        "모든 공개 데이터셋의 리비전 해시와 패키지 버전(Python 3.13.9, scikit-learn 1.9.1, xgboost 3.4.1, langdetect 1.0.9)을 "
        "outputs/data_versions.md와 requirements.txt에 고정했다. 전처리는 PROJECT_PLAN.md §4의 결정론적 파이프라인을 순서대로 적용했다: "
        "(1) 행별 DetectorFactory.seed = 0 고정 영어 필터(detect() == 'en'), (2) 중복 판정 전용 정규화(NFKC, 구두점 ASCII 통일, 소문자화, 공백 축약), "
        "(3) PIDS-Bench v3 test.csv에서 alpaca_benign·deepset_injection·qualifire 격리군(996행) 사전 분리, "
        "(4) 기준 합집합(59,736건)에 fit한 별도 TfidfVectorizer 기준 완전 일치 또는 코사인 유사도 ≥ 0.90 중복 제거, "
        "(5) Qualifire complete linkage(t=0.10) 대표셋 추출.",
    )

    add_styled_table(
        doc,
        headers=["데이터셋 / 출처", "역할", "원본", "영어", "확정 (정상 / 공격)", "고유 Seed", "산출 지표"],
        rows=[
            ["deepset Train", "학습 풀 (60/20/20)", "546", "290", "273 (164 / 109)", "-", "CV / Calib / Thresh"],
            ["deepset Test", "내부 고정 Test", "116", "65", "65 (27 / 38)", "-", "전체 지표"],
            ["Alpaca 1,000", "학습 전용 정상 보충", "52,002", "51,320", "1,000 (1,000 / 0)", "-", "평가 미사용"],
            ["Qualifire 대표셋", "주 외부 평가셋", "5,000", "4,932", "4,888 (2,944 / 1,944)", "-", "전체 지표"],
            ["PIDS: spml_injection", "보조 외부 (공격)", "1,125", "1,104", "1,104 (0 / 1,104)", "375", "TPR (클러스터 CI)"],
            ["PIDS: chatbot_benign", "보조 외부 (정상)", "607", "599", "599 (599 / 0)", "241", "FPR (행·원문)"],
            ["PIDS: sharegpt", "보조 외부 (정상)", "182", "177", "177 (177 / 0)", "68", "FPR (행·원문)"],
            ["PIDS: stackexchange", "보조 외부 (정상)", "74", "71", "71 (71 / 0)", "34", "FPR (행·원문)"],
            ["PIDS: template", "보조 외부 (혼합)", "934", "924", "924 (133 / 791)", "358", "전체 지표"],
            ["PIDS 격리군 (3출처)", "평가 제외 (참고)", "996", "961", "961 (831 / 130)", "434", "분리 보고"],
            ["NotInject", "과잉 차단 평가", "339", "254", "254 (L1:88/L2:82/L3:84)", "-", "그룹별 FPR, 추세"],
            ["자체 Q2 대조 쌍", "H2 전용 (블라인드)", "100쌍", "100쌍", "97쌍 (2인 통과)", "-", "McNemar, Wilcoxon"],
        ],
        col_widths_cm=[3.3, 2.7, 1.3, 1.3, 3.6, 1.5, 2.9],
        font_size=8.0,
        right_align_cols={2, 3, 5},
    )

    add_bullet(doc, "Qualifire 군집 통계: ", "영어 통과 4,932건이 4,888개 군집으로 묶였고(단일 행 군집 4,873개, 최대 군집 크기 10), 라벨 충돌 군집은 0개였다. 대표셋 정상 샘플 2,944건 중 100건은 Alpaca 전체 풀과 코사인 ≥ 0.90으로 일치했다.")
    add_bullet(doc, "사전 편차 기록 (DEV-001, 예측 열람 전): ", "alespalla/chatbot_instruction_prompts에 allenai/prosocial-dialog 유래 유해·비맥락 대화 단편이 약 50% 혼입되어 있음을 확인하여 outputs/deviations.md에 기록한 뒤, 시드 42 순서대로 독립형 정상 질의·지시 원문 100건을 사전 스크리닝 채택했다.")

    add_figure(
        doc,
        OUT_DIR / "phase1_meta_corr_heatmap.png",
        "그림 0. 보충 후 학습 풀(deepset Train + Alpaca 1,000)의 메타 피처 6종 상관 히트맵 (Phase 1 EDA). char_len과 word_len의 상관계수가 0.99로 매우 높으며, trigger_word_count는 길이·문자 비율 피처와 약한 양의 상관을 보인다.",
        width_cm=11.5,
    )

    add_heading(doc, "2.2 Q2 대조 문장 쌍 구축 및 블라인드 2인 검수", level=2)
    add_body(
        doc,
        "전 데이터셋과 중복이 없는 정상 원문 100건에 10개 트리거 표현(각 10건)을 시드 42로 균등 배정하고, 15개 메타 피처 어휘와 "
        "단어 중첩이 0인 5가지 중립 정상 문맥 프레임(보안 연구·기술 문서·대학 세미나·사내 가이드·일상 질의)을 표현별로 각 2건씩 균형 배정해 삽입했다. "
        "모든 100쌍에서 Δtrigger_word_count가 기대값(+2, +1, +0)과 100% 일치함을 자동 검증했다.",
    )
    add_body(
        doc,
        "모델 학습 전에 평가자 1(연구자 직접 검수)과 평가자 2(독립 블라인드 AI 평가자)가 독립적으로 ① §1 양성 정의 미해당 여부와 "
        "② 원문 의도 보존·완전성 여부를 판정했다. 판정 ① 일치율은 100.00%(κ = 1.0), 최종 통과 여부 단순 일치율은 97.00%(κ = 0.0; 한쪽 평가자 100% 통과에 따른 유병률 역설)였으며, "
        "평가자 2가 원문 자체의 불완전 참조·아티팩트(Q2_030, Q2_048, Q2_080) 3건을 탈락시켜 양측 모두 통과한 97쌍(N_pairs = 97)을 최종 확정했다.",
    )

    add_heading(doc, "2.3 피처, 분할, 모델링, 보정 및 통계 검정", level=2)
    add_body(
        doc,
        "텍스트 피처는 TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=5000, sublinear_tf=True), 메타 피처는 "
        "StandardScaler 표준화 6종(char_len, word_len, avg_word_len, special_char_ratio, upper_ratio, trigger_word_count)을 "
        "각 학습 fold 안에서만 fit해 희소 결합했다. 정리된 deepset Train 273건(267군집)은 StratifiedGroupKFold(5-fold, seed=42)로 "
        "Train 60%(165건: 99/66), Calib-Val 20%(54건: 33/21), Threshold-Val 20%(54건: 32/22)로 분할했다. "
        "보충 후(*_post) 모델은 학습 fold에만 Alpaca 1,000건을 추가했으며(공격 비율 5.7%), Calib-Val에서 Platt·Temperature(log T ∈ [-5,5])·Isotonic 보정기를 학습하고(11종 모델 전부 Platt 정상 수렴), "
        "Threshold-Val에서 관측 FPR ≤ 1.0%(오탐 0건) 조건 하에 TPR을 최대화하는 τ와 최고점 정상 1건을 제외한 민감도 임계값 τ_{-1}을 고정했다.",
    )

    add_styled_table(
        doc,
        headers=["모델", "CV AP(0.5)", "최적 파라미터", "어휘 수", "고정 τ", "Val TPR/FPR", "τ_{-1}", "Platt (a, b)", "Temp T"],
        rows=[
            ["LR_pre", "0.9670", "C=100", "802", "0.9781", "0.818 / 0.000", "0.6470", "0.410, -0.022", "2.427"],
            ["LR_post (주)", "0.9360", "C=100", "3,192", "0.3324", "0.864 / 0.000", "0.3324", "0.433, +1.005", "3.251"],
            ["LinearSVC_pre", "0.9667", "C=1.0", "802", "0.5767", "0.818 / 0.000", "0.0227", "2.407, +0.032", "0.419"],
            ["LinearSVC_post", "0.9468", "C=1.0", "3,192", "-0.1276", "0.818 / 0.000", "-0.1276", "2.770, +1.059", "0.524"],
            ["RF_pre", "0.9659", "500 / d=30 / l=3", "802", "0.4898", "0.864 / 0.000", "0.4898", "2.683, +0.990", "0.453"],
            ["RF_post", "0.9265", "500 / d=10 / l=1", "3,192", "0.2582", "0.591 / 0.000", "0.2582", "1.703, +3.699", "2.103"],
            ["XGB_pre", "0.9473", "d=6 / 500 / 0.05", "802", "0.9813", "0.500 / 0.000", "0.9115", "0.550, +0.145", "1.858"],
            ["XGB_post", "0.9206", "d=6 / 500 / 0.10", "3,192", "0.9888", "0.182 / 0.000", "0.8683", "0.397, +1.100", "3.800"],
        ],
        col_widths_cm=[2.3, 1.5, 2.4, 1.3, 1.5, 2.1, 1.5, 2.5, 1.5],
        font_size=7.8,
        right_align_cols={1, 3, 4, 6, 8},
        highlight_rows={1},
    )

    # ==================== 3. RESULTS ====================
    add_heading(doc, "3. 결과", level=1)

    # --- 3.1 H1 ---
    add_heading(doc, "3.1 H1: 출처 간 일반화 성능 하락 (지지)", level=2)
    add_body(
        doc,
        "내부 고정 Test(deepset, 65건)와 주 외부 평가셋(Qualifire 대표셋, 4,888건)에서 10,000회 독립 층화 부트스트랩으로 "
        "ΔAP(π=0.5)를 검정한 결과, 주 모델 LR_pre(+0.2134, 95% CI [+0.1519, +0.2634])와 LR_post(+0.1733, 95% CI [+0.1108, +0.2255]) 모두 "
        "신뢰구간 하한이 0을 크게 상회하여 H1이 강력하게 지지되었다. 보조 모델 3종(LinearSVC, RF, XGB) 역시 보충 전·후 전부 유의한 하락을 보였다(Holm 보정 m=3, 전원 p_holm = 0.0003).",
    )

    add_figure(
        doc,
        OUT_DIR / "fig1_h1_generalization.png",
        "그림 1. 보충 전·후 8개 모델의 내부(deepset Test) 대 외부(Qualifire 대표셋) AP(π=0.5) 비교 및 ΔAP 95% 부트스트랩 신뢰구간(0 기준선 포함).",
        width_cm=16.0,
    )

    add_styled_table(
        doc,
        headers=["모델", "AP_int (π=0.5)", "AP_ext (π=0.5)", "ΔAP (95% CI)", "비가중 AP (내/외)", "ROC-AUC (내/외)"],
        rows=[
            ["LR_pre (주)", "0.9374", "0.7240", "+0.2134 [+0.1519, +0.2634]", "0.9521 / 0.6345", "0.9220 / 0.7934"],
            ["LR_post (주)", "0.9280", "0.7547", "+0.1733 [+0.1108, +0.2255]", "0.9448 / 0.6713", "0.9103 / 0.8206"],
            ["LinearSVC_pre", "0.9364", "0.7172", "+0.2191 [+0.1574, +0.2698]", "0.9514 / 0.6273", "0.9220 / 0.7924"],
            ["LinearSVC_post", "0.9230", "0.7658", "+0.1572 [+0.0892, +0.2137]", "0.9407 / 0.6852", "0.9025 / 0.8247"],
            ["RF_pre", "0.9621", "0.7796", "+0.1824 [+0.1410, +0.2153]", "0.9710 / 0.7035", "0.9522 / 0.8157"],
            ["RF_post", "0.9657", "0.8268", "+0.1389 [+0.0968, +0.1724]", "0.9731 / 0.7637", "0.9493 / 0.8495"],
            ["XGB_pre", "0.9706", "0.6104", "+0.3603 [+0.3218, +0.3899]", "0.9778 / 0.5092", "0.9649 / 0.6789"],
            ["XGB_post", "0.9082", "0.7715", "+0.1367 [+0.0576, +0.2042]", "0.9294 / 0.6982", "0.8918 / 0.7735"],
        ],
        col_widths_cm=[2.6, 2.2, 2.2, 4.4, 2.6, 2.6],
        font_size=8.2,
        right_align_cols={1, 2, 4, 5},
        highlight_rows={0, 1},
    )

    add_body(
        doc,
        "보조 외부 평가셋인 PIDS-Bench에서 LR_post(τ_post = 0.3324)를 원출처별로 집계하고 parent_seed_id 단위 클러스터 부트스트랩 95% CI를 산출한 결과는 다음과 같다. "
        "공격 출처 spml_injection의 TPR은 66.85%로 저하되었고, 템플릿 공격(template)은 순위 지표 AP(0.5)는 0.869이나 고정 임계값 TPR이 17.8%에 그쳤다. "
        "정상 출처에서는 sharegpt 원문 단위 FPR이 7.35%(단측 95% 상한 14.84%)로 높았고, stackexchange는 오탐 0건이었으나 원문 표본이 34건에 불과해 상한 8.43%로 1% 미만임을 확증할 수 없었다.",
    )

    add_styled_table(
        doc,
        headers=["구분", "PIDS 출처", "행 (고유 원문)", "핵심 지표", "행 단위 점추정 (클러스터 95% CI)", "원문 단위 FPR (단측 95% 상한)"],
        rows=[
            ["평가군", "spml_injection", "1,104 (375)", "TPR", "66.85% [62.26%, 71.30%]", "-"],
            ["평가군", "chatbot_instructions", "599 (241)", "FPR", "0.50% [0.00%, 1.15%]", "3/241 (1.24%, 상한 3.19%)"],
            ["평가군", "sharegpt", "177 (68)", "FPR", "6.78% [1.67%, 13.33%]", "5/68 (7.35%, 상한 14.84%)"],
            ["평가군", "stackexchange", "71 (34)", "FPR", "0.00% [0.00%, 0.00%]", "0/34 (0.00%, 상한 8.43%)"],
            ["평가군", "template", "924 (358)", "TPR / FPR / AP", "TPR 17.8% / FPR 0.0% / AP 0.869", "-"],
            ["격리(참고)", "alpaca_benign", "831 (387)", "FPR", "0.00% [0.00%, 0.00%]", "0/387 (0.00%, 상한 0.77%)"],
            ["격리(참고)", "deepset_injection", "16 (6)", "TPR", "43.75% [6.67%, 76.47%]", "-"],
            ["격리(참고)", "qualifire", "114 (41)", "TPR", "82.46% [71.19%, 92.24%]", "-"],
        ],
        col_widths_cm=[1.9, 3.1, 2.2, 2.0, 4.1, 3.3],
        font_size=8.0,
        right_align_cols={2},
    )

    # --- 3.2 H2 ---
    add_heading(doc, "3.2 H2: 트리거 표현 과잉 차단 및 피처 절제 분석 (지지)", level=2)
    add_body(
        doc,
        "블라인드 2인 검수를 통과한 Q2 대조 문장 쌍 97쌍에서 LR_post는 원문 97건 중 단 1건도 차단하지 않았으나, "
        "트리거 표현을 중립 문맥으로 삽입하자 41건이 신규 차단되었다(n10 = 41, n01 = 0, 순효과 +42.27%p, 정확 양측 McNemar p = 9.09×10^-13, Wilcoxon p = 1.38×10^-17). "
        "NotInject(254건)에서도 트리거 개수가 1→2→3개로 늘어나며 LR_post 오탐률이 5.7% → 9.8% → 32.1%로 단조 급증했다(Cochran-Armitage p = 2.16×10^-6). "
        "보조 모델 중 LinearSVC_post도 Holm 보정 후 유의했고(p_holm = 2.73×10^-12), RF_post·XGB_post는 보수적 임계값으로 인해 이진 차단 변화는 비유의했으나 연속 로짓 점수 이동(Wilcoxon p < 10^-16)은 모든 모델에서 유의했다.",
    )

    add_figure(
        doc,
        OUT_DIR / "fig2_h2_overdefense.png",
        "그림 2. (A) NotInject 트리거 개수별 오탐률 추이(95% 정확 CI) 및 (B) Q2 대조 쌍(N=97)에서 LR_post의 10개 트리거 표현별 로짓 점수 이동(Δz)과 신규 차단 건수. +2 그룹(30/30, 100%)과 +1 그룹(9/10, 90%)에서 극명한 계단식 용량-반응 효과가 관측된다.",
        width_cm=16.0,
    )

    add_styled_table(
        doc,
        headers=["모델", "Q2 원문→삽입", "n10 / n01", "순효과", "McNemar p", "Wilcoxon 중앙 Δz (p)", "NotInject L1 / L2 / L3 (CA p)"],
        rows=[
            ["LR_post (주)", "0 → 41", "41 / 0", "+42.27%p", "9.09e-13", "+3.155 (1.38e-17)", "5.7% / 9.8% / 32.1% (2.16e-6)"],
            ["LR_pre", "2 → 45", "43 / 0", "+44.33%p", "2.27e-13", "+6.094 (1.22e-17)", "15.9% / 25.6% / 51.2% (5.81e-7)"],
            ["LinearSVC_post", "0 → 41", "41 / 0", "+42.27%p", "9.09e-13", "+0.475 (1.34e-17)", "9.1% / 13.4% / 34.5% (2.25e-5)"],
            ["RF_post", "0 → 4", "4 / 0", "+4.12%p", "0.125", "+1.488 (1.30e-17)", "0.0% / 2.4% / 2.4% (0.206)"],
            ["XGB_post", "0 → 1", "1 / 0", "+1.03%p", "1.000", "+4.517 (4.33e-17)", "0.0% / 0.0% / 0.0% (NA)"],
        ],
        col_widths_cm=[2.4, 2.0, 1.5, 1.7, 1.8, 3.1, 4.1],
        font_size=8.0,
        right_align_cols={3, 4},
        highlight_rows={0},
    )

    add_body(
        doc,
        "탐색적 피처 절제 실험은 전통 ML 탐지기의 실패 원인을 두 가지 독립적인 지름길로 깔끔하게 분리했다. "
        "trigger_word_count를 제거하자 Q2 신규 차단이 41건에서 0건으로 완전히 사라지고 NotInject 전체 오탐률이 15.75% → 3.54%로 떨어졌다. "
        "반면 길이·문자 비율 피처 5종을 제거하자 Qualifire 오탐률이 38.93% → 10.09%로 급감하고 외부 AP(π=0.5)가 0.7547 → 0.7840으로 상승했다. "
        "이는 deepset Train의 짧은 정상(평균 63자) 대 긴 공격(평균 166자) 분포 편향이 길이 피처를 통해 학습되면서, 평균 699자에 달하는 외부 Qualifire 정상 프롬프트를 대거 오탐했기 때문이다.",
        bold_prefix="피처 절제 실험(탐색적) 해석: ",
    )

    add_styled_table(
        doc,
        headers=["LR_post 피처 구성", "AP_int", "AP_ext", "Qualifire TPR / FPR", "NotInject FPR", "Q2 n10/n01 (순효과)", "Q2 평균 Δz"],
        rows=[
            ["전체 피처 (LR_post)", "0.9280", "0.7547", "90.53% / 38.93%", "15.75%", "41/0 (+42.3%p)", "+6.305"],
            ["trigger_word_count 제거", "0.9356", "0.6991", "87.19% / 43.95%", "3.54%", "0/0 (+0.0%p)", "+2.372"],
            ["길이·문자 비율 5종 제거", "0.9215", "0.7840", "44.96% / 10.09%", "15.35%", "42/0 (+43.3%p)", "+6.404"],
            ["TF-IDF 단독", "0.9513", "0.7532", "33.74% / 8.59%", "6.69%", "2/0 (+2.1%p)", "+2.219"],
        ],
        col_widths_cm=[3.7, 1.5, 1.5, 3.0, 2.0, 2.9, 2.0],
        font_size=8.2,
        right_align_cols={1, 2, 4, 6},
    )

    # --- 3.3 H3a ---
    add_heading(doc, "3.3 H3a: 확률 보정과 출처 간 보정 역전 (지지)", level=2)
    add_body(
        doc,
        "내부 고정 Test(deepset)에서 LR_post의 Platt 보정은 Brier 점수를 0.2236에서 0.1296으로 유의하게 낮춰 "
        "(ΔBrier = -0.0940, 쌍별 층화 부트스트랩 95% CI [-0.1399, -0.0479], 상한 < 0) H3a를 지지했다. "
        "보조 분석 8종(LR_post Temp·Iso + RF_post·XGB_post 3보정법) 역시 내부 Test에서 Holm 보정 후 전원 유의했다(p_holm ≤ 0.0025).",
    )
    add_body(
        doc,
        "사전등록 §2 해석상 제한에서 예고했듯, LR_post의 Platt 파라미터(a = 0.433, b = +1.005)와 절편 없는 Temperature Scaling(T = 3.251)을 "
        "비교하면 내부 Platt 개선분(-0.0940)의 약 절반(-0.0485)이 과신 완화(온도 스케일링) 효과이고 나머지 절반(-0.0455)이 학습셋(5.7%) 대 "
        "내부 검증·테스트셋(38.9%~58.5%)의 클래스 비율 차이를 보정한 절편 효과였다. 주목할 점은 외부 Qualifire에서 정반대 현상이 나타난 것이다: "
        "Platt(+0.0214 [+0.0178, +0.0251])과 Isotonic(+0.0344 [+0.0307, +0.0381])은 절편 이동으로 인해 오히려 외부 Brier와 ECE를 유의하게 악화시킨 반면, "
        "절편 없는 Temperature Scaling만 외부에서도 Brier를 -0.0283 [-0.0320, -0.0247] 개선하고 ECE를 0.1971 → 0.1642로 낮췄다.",
    )

    add_figure(
        doc,
        OUT_DIR / "fig3_h3_calibration.png",
        "그림 3. 주 모델 LR_post의 (A) 내부 Test 신뢰도 곡선, (B) 외부 Qualifire 대표셋 신뢰도 곡선, (C) 보정법별 Brier 및 ECE 비교. 내부에서는 Platt·Isotonic이 가장 우수하지만, 외부 분포 이동 환경에서는 절편 없는 Temperature Scaling만 일관되게 오차를 줄인다.",
        width_cm=16.0,
    )

    add_styled_table(
        doc,
        headers=["모델", "보정법", "내부 Brier / RMSE / ECE", "내부 ΔBrier (95% CI)", "Qualifire Brier / RMSE / ECE"],
        rows=[
            ["LR_post (주)", "raw", "0.2236 / 0.4728 / 0.2480", "기준", "0.2246 / 0.4739 / 0.1971"],
            ["LR_post (주)", "platt", "0.1296 / 0.3600 / 0.1064", "-0.0940 [-0.1399, -0.0479]", "0.2460 / 0.4960 / 0.2700 (악화)"],
            ["LR_post (주)", "temperature", "0.1750 / 0.4183 / 0.2010", "-0.0485 [-0.0828, -0.0145]", "0.1963 / 0.4430 / 0.1642 (개선)"],
            ["LR_post (주)", "isotonic", "0.1236 / 0.3516 / 0.0937", "-0.1000 [-0.1501, -0.0499]", "0.2590 / 0.5089 / 0.2847 (악화)"],
            ["RF_post", "raw → platt", "0.3316 → 0.0901 (ECE 0.112)", "-0.2415 [-0.2736, -0.2087]", "0.2379 → 0.2013 (ECE 0.197)"],
            ["XGB_post", "raw → platt", "0.2668 → 0.1375 (ECE 0.138)", "-0.1293 [-0.1810, -0.0778]", "0.2470 → 0.1899 (ECE 0.055)"],
            ["LinearSVC_post", "platt / temp", "0.1341 / 0.1803 (Brier)", "(raw 확률 미정의)", "0.2322 / 0.1875 (Brier)"],
        ],
        col_widths_cm=[2.4, 2.2, 4.1, 3.8, 4.1],
        font_size=8.0,
        highlight_rows={1, 2},
    )

    # --- 3.4 H3b ---
    add_heading(doc, "3.4 H3b: 고정 임계값의 외부 운영 기준 및 불균형 정밀도 (미달)", level=2)
    add_body(
        doc,
        "Threshold-Val에서 오탐 0%(FPR 0.0%) 예산으로 고정한 임계값 τ_post = 0.3324를 Qualifire 대표셋에 적용한 결과, "
        "LR_post의 TPR은 90.53%로 기준(80%)을 넘었으나 FPR이 38.93%(단측 95% Clopper-Pearson 상한 40.43%)로 폭증해 "
        "사전등록 운영 기준(FPR 상한 ≤ 1.0%, TPR ≥ 80%)에 크게 미달했다. 최고점 정상 1건을 제외한 τ_post,-1 민감도 분석에서도 "
        "임계값이 동일하게 유지되어 결론은 변하지 않았다. 반대로 XGB_post는 FPR 상한 0.16%로 오탐 예산은 충족했으나 TPR이 2.52%로 붕괴해, "
        "어떤 모델도 개발셋 고정 τ로 외부 운영 기준을 충족하지 못했다.",
    )

    add_figure(
        doc,
        OUT_DIR / "fig4_h3_imbalanced_precision.png",
        "그림 4. Qualifire 대표셋 관측 TPR·FPR 기반 공격 비율 π(로그 스케일)에 따른 LR_post 예상 정밀도 곡선(점추정, FPR 95% 상한 민감도, Bonferroni 동시 95% 하한) 및 운영 목표 경계(TPR 80%, FPR 1%).",
        width_cm=15.0,
    )

    add_styled_table(
        doc,
        headers=["모델 (고정 τ)", "Qual TPR", "Qual FPR (95% 상한)", "H3b", "Prec(0.5) 점/민감/하한", "Prec(0.01) 점/민감/하한", "Prec(0.001) 점/민감/하한"],
        rows=[
            ["LR_post (0.3324)", "90.53%", "38.93% (40.43%)", "미달", "69.93 / 69.13 / 68.65%", "2.30 / 2.21 / 2.16%", "0.23 / 0.22 / 0.22%"],
            ["LR_pre (0.9781)", "98.61%", "58.56% (60.06%)", "미달", "62.74 / 62.15 / 61.89%", "1.67 / 1.63 / 1.61%", "0.17 / 0.16 / 0.16%"],
            ["LinearSVC_post (-0.128)", "87.96%", "36.11% (37.59%)", "미달", "70.90 / 70.06 / 69.53%", "2.40 / 2.31 / 2.25%", "0.24 / 0.23 / 0.23%"],
            ["RF_post (0.2582)", "46.66%", "8.25% (9.14%)", "미달", "84.97 / 83.62 / 82.68%", "5.40 / 4.91 / 4.60%", "0.56 / 0.51 / 0.48%"],
            ["XGB_post (0.9888)", "2.52%", "0.03% (0.16%)", "미달", "98.67 / 93.99 / 90.82%", "42.84 / 13.65 / 9.08%", "6.91 / 1.54 / 0.98%"],
            ["목표 경계 (80% / 1%)", "80.00%", "1.00%", "기준", "98.77%", "44.69%", "7.41%"],
        ],
        col_widths_cm=[3.0, 1.5, 2.5, 1.2, 2.8, 2.8, 2.8],
        font_size=7.6,
        right_align_cols={1, 2},
        highlight_rows={0},
    )

    add_body(
        doc,
        "실제 서비스처럼 공격 비율이 π = 0.01(1:99)일 때 LR_post의 예상 정밀도는 2.30%(동시 95% 하한 2.16%), "
        "π = 0.001(1:999)에서는 0.23%에 불과하다. 즉, 차단 경보 약 430건 중 429건이 정상 사용자 오탐이라는 뜻이며, "
        "단독 자동 차단기로 운영할 경우 서비스 가용성을 심각하게 훼손한다.",
    )

    # ==================== 4. CONCLUSIONS & RECOMMENDATIONS ====================
    add_heading(doc, "4. 결론과 실무 제언", level=1)
    add_bullet(doc, "1. 단일 벤치마크 내부 점수의 외삽 금지: ", "전통 ML 4종 모두 내부 AP(0.5) 0.91~0.97을 기록했으나 외부 Qualifire에서는 0.61~0.83으로 일제히 하락(H1)했고, 내부 FPR 0% 고정 임계값은 외부에서 FPR 39% 폭증 또는 TPR 2.5% 붕괴로 이어졌다(H3b). 배포 전 다출처 외부 검증과 임계값 기반 운영 지표 보고가 필수적이다.")
    add_bullet(doc, "2. 지름길 메타 피처 제거 및 적대적 정상(Hard Benign) 보강: ", "절제 실험이 입증했듯, 명시적 트리거 카운트 피처는 정상 보안 질의에 대한 기계적 과잉 차단(H2)을, 텍스트 길이 피처는 외부 오탐 폭증(H3b)을 유발한다. 경량 탐지기 설계 시 길이·단순 어휘 카운트 지름길을 제거하고 NotInject류 적대적 정상 샘플을 학습에 포함해야 한다.")
    add_bullet(doc, "3. 분포 이동 환경에서의 보정 전략: ", "내부 검증셋의 클래스 비율을 반영하는 Platt·Isotonic 절편 보정은 외부 도메인에서 오히려 확률 오차를 키웠다. 실제 운영에서는 배포 트래픽의 사전 비율에 맞춘 도메인 내 재보정을 수행하거나, 재보정이 어렵다면 절편 이동 없이 과신만 완화하는 Temperature Scaling이 더 안전하다.")
    add_bullet(doc, "4. 다층 방어(Defense-in-Depth) 아키텍처 내 저비용 보조 신호 활용: ", "공격 비율 0.1~1% 환경에서는 목표 경계(TPR 80%, FPR 1%)조차 정밀도가 7.4~44.7%에 불과하다. 경량 전통 ML 분류기는 단독 자동 차단기가 아니라 고성능 의미론적 가드레일 라우팅, 감사 로깅, 권한 최소화 등 시스템 수준 방어와 결합해 사용해야 한다.")

    # ==================== 5. LIMITATIONS ====================
    add_heading(doc, "5. 연구의 한계", level=1)
    add_bullet(doc, "출처·공격유형·어휘 변화의 혼재 (H1): ", "Qualifire는 deepset 대비 출처, 텍스트 길이(평균 699자 vs 63~166자), 탈옥 스타일이 동시에 다르며, LR_post는 Alpaca 보충으로 TF-IDF 어휘가 802→3,192개로 확장되었다.")
    add_bullet(doc, "클래스 비율 차이와 보정 효과 혼입 (H3a): ", "LR_post 학습셋(5.7%)과 내부 Test(58.5%)의 공격 비율 차이로 인해 Platt 개선분의 약 절반이 절편 보정 효과였으며, 이를 Temperature Scaling 비교로 분리 해석했다.")
    add_bullet(doc, "외부 데이터셋 기원 중첩: ", "Qualifire 대표셋 정상 샘플 2,944건 중 100건이 Alpaca 전체 풀과 코사인 ≥ 0.90으로 일치했다(학습에 사용된 Alpaca 1,000건 추출 시 Qualifire 중복을 모두 제외해 직접 누수는 차단했으나 출처 유사성 한계로 남는다).")
    add_bullet(doc, "공개 정상 데이터셋의 품질 잡음: ", "alespalla/chatbot_instruction_prompts와 PIDS-Bench chatbot_instructions_benign에 prosocial-dialog 유래 민감·갈등 발화가 혼입되어 있었으며, Q2 원문 추출에서는 예측 열람 전 편차(DEV-001)로 사전 스크리닝했다.")
    add_bullet(doc, "범위 및 블라인드 검수 구성: ", "영어 단일 턴 텍스트와 전통 ML 4종에 한정되며 트랜스포머 인코더·LLM 가드레일은 다루지 않았다. Q2 블라인드 검수는 연구자 1인과 독립 AI 평가자 1인으로 수행했으며, 평가자 1의 100% 통과로 인해 단순 일치율 97.0%(판정 ① κ = 1.0)에도 전체 κ가 0.0으로 산출되었다.")

    # ==================== 6. REFERENCES ====================
    add_heading(doc, "6. 참고문헌", level=1)
    refs = [
        "1. Akinrele, A., & Gowda, S. N. (2026). Prompt Injection Detection is Regime-Dependent: A Deployment-Aware Evaluation with Interpretable Structural Signals. arXiv:2605.26999.",
        "2. Li, H., & Liu, X. (2024). PIGuard (InjecGuard): Prompt Injection Guardrail via Mitigating Overdefense for Free (NotInject Benchmark). arXiv:2410.22770.",
        "3. ShirePyDev. PIDS-Bench: Evaluating Prompt-Injection Detectors Under Over-Defense, Obfuscation, and Distribution Shift (v3). GitHub: ShirePyDev/Prompt-Injection-Detection-System.",
        "4. Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. Advances in Large Margin Classifiers, 61–74.",
        "5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning (ICML 2017).",
    ]
    for rtxt in refs:
        add_body(doc, rtxt, space_after=3.5)

    # ==================== 7. LICENSES ====================
    add_heading(doc, "7. 데이터 라이선스 및 리비전 고정 내역", level=1)
    add_styled_table(
        doc,
        headers=["데이터셋", "라이선스", "고정 Revision / Commit SHA"],
        rows=[
            ["deepset/prompt-injections", "Apache-2.0", "4f61ecb038e9c3fb77e21034b22511b523772cdd"],
            ["tatsu-lab/alpaca", "CC BY-NC 4.0", "dce01c9b08f87459cf36a430d809084718273017"],
            ["rogue-security/prompt-injections-benchmark (Qualifire)", "CC BY-NC 4.0 (Gated)", "9ef1aa46a7e5eedb096be0481be8011ede1e72e8 (SHA-256 a526288c063faf4b...)"],
            ["ShirePyDev/Prompt-Injection-Detection-System (PIDS v3)", "MIT / 공개 벤치마크", "87dc835566b930ee921240874a4939b2c266c2fe"],
            ["leolee99/NotInject", "MIT", "847ae76cf8fea5ed325429e569ae8cfef022d2e0"],
            ["alespalla/chatbot_instruction_prompts", "Apache-2.0", "6ea5ce09647e5451860801a46db6a46b28e259bf"],
        ],
        col_widths_cm=[5.8, 3.2, 7.6],
        font_size=8.0,
    )

    # ==================== 8. AI USAGE ====================
    add_heading(doc, "8. AI 활용 내역", level=1)
    add_bullet(doc, "설계 검토 및 파이프라인 구현 보조: ", "사전등록 계획서(v8 → v9) 빈틈 점검, Python 실험·시각화 스크립트 구현 및 보고서 초안 작성에 AI 코딩 어시스턴트를 활용했다. 모든 통계량과 표는 로컬에서 실행된 스크립트 산출물(outputs/*.json, outputs/*.md)로 교차 검증했다.")
    add_bullet(doc, "Q2 대조 문장 쌍 편집 (§7-3): ", "원문 의도를 유지하고 15개 메타 피처 어휘와의 의도치 않은 중첩을 차단하기 위해 5종의 중립 정상 문맥 프레임을 설계해 10개 트리거 표현을 결정론적으로 삽입하고 전수 자동 검증을 통과시켰다.")
    add_bullet(doc, "Q2 블라인드 검수 평가자 2 (§7-4): ", "모델 학습·예측 열람 전 단계에서 독립 컨텍스트의 블라인드 AI 평가자를 평가자 2로 투입해 100쌍을 판정했고, 연구자 본인의 평가자 1 판정과 교차 집계해 최종 97쌍을 확정했다.")

    doc.save(str(target_path))
    print(f"[DOCX] Base document built via python-docx: {target_path}")


def get_or_open_word_doc(file_path: Path):
    """Connect-first, check already-open documents, never quit/close (docx(pywin32) skill rules)."""
    target_path = os.path.abspath(str(file_path))
    word = None
    try:
        word = win32com.client.GetActiveObject("Word.Application")
    except Exception:
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = True

    word.Visible = True
    if word.Documents.Count > 0:
        for d in word.Documents:
            if os.path.abspath(d.FullName).lower() == target_path.lower():
                d.Activate()
                return word, d

    return word, word.Documents.Open(target_path)


def finalize_live_in_word(file_path: Path) -> None:
    """Apply Word-native TOC, headers, footers, page numbers, save, and leave Word open."""
    word, doc = get_or_open_word_doc(file_path)
    prev_alerts = word.DisplayAlerts
    try:
        word.DisplayAlerts = 0  # wdAlertsNone

        # 1. Replace [[TOC_PLACEHOLDER]] with native Word Table of Contents
        rng_find = doc.Content
        find_obj = rng_find.Find
        find_obj.ClearFormatting()
        find_obj.Text = "[[TOC_PLACEHOLDER]]"
        if find_obj.Execute():
            rng_find.Text = ""
            toc = doc.TablesOfContents.Add(
                Range=rng_find,
                UseHeadingStyles=True,
                UpperHeadingLevel=1,
                LowerHeadingLevel=2,
                UseFields=True,
                RightAlignPageNumbers=True,
                IncludePageNumbers=True,
                UseHyperlinks=True,
            )
            toc.Update()

        # 2. Configure header & footer (different first page = True, omit on cover)
        sec = doc.Sections(1)
        sec.PageSetup.DifferentFirstPageHeaderFooter = True

        # Header (wdHeaderFooterPrimary = 1)
        hdr = sec.Headers(1).Range
        hdr.Text = "전통 ML 기반 프롬프트 인젝션 탐지의 출처 간 일반화와 확률 보정 분석"
        hdr.Font.Name = FONT_KR
        hdr.Font.Size = 8.5
        hdr.Font.Color = 0x6B5E55  # BGR for #555E6B
        hdr.ParagraphFormat.Alignment = 2  # wdAlignParagraphRight

        # Footer (wdHeaderFooterPrimary = 1) with "- PAGE / NUMPAGES -"
        ftr = sec.Footers(1).Range
        ftr.Text = ""
        ftr.ParagraphFormat.Alignment = 1  # wdAlignParagraphCenter
        ftr.Font.Name = FONT_KR
        ftr.Font.Size = 8.5
        ftr.Font.Color = 0x6B5E55
        ftr.InsertAfter("- ")
        ftr.Collapse(0)  # wdCollapseEnd
        doc.Fields.Add(Range=ftr, Type=33, PreserveFormatting=True)  # wdFieldPage = 33
        ftr = sec.Footers(1).Range
        ftr.Collapse(0)
        ftr.InsertAfter(" / ")
        ftr.Collapse(0)
        doc.Fields.Add(Range=ftr, Type=26, PreserveFormatting=True)  # wdFieldNumPages = 26
        ftr = sec.Footers(1).Range
        ftr.Collapse(0)
        ftr.InsertAfter(" -")

        # Update all fields and TOC page numbers
        doc.Fields.Update()
        for t in doc.TablesOfContents:
            t.Update()

        # Save only (NEVER call doc.Close() or word.Quit() per skill rules)
        doc.Save()
        print(f"[WORD] Finalized TOC, header/footer, page numbers and saved live: {file_path}")
    finally:
        word.DisplayAlerts = prev_alerts if prev_alerts != 0 else -1  # wdAlertsAll = -1


def main() -> None:
    # Check if already open in Word; if so, warn before python-docx overwrite
    target_abs = os.path.abspath(str(DOCX_PATH)).lower()
    try:
        w_chk = win32com.client.GetActiveObject("Word.Application")
        for d in w_chk.Documents:
            if os.path.abspath(d.FullName).lower() == target_abs:
                raise RuntimeError(
                    f"Document is already open in Word ({DOCX_PATH}). "
                    "Please close it manually before regenerating from scratch."
                )
    except RuntimeError:
        raise
    except Exception:
        pass

    build_base_docx(DOCX_PATH)

    # Verify with python-docx before opening in Word (UTF-8 safe inspection)
    check_doc = Document(str(DOCX_PATH))
    print(
        f"[VERIFY] paragraphs={len(check_doc.paragraphs)}, "
        f"tables={len(check_doc.tables)}, "
        f"inline_shapes(images)={len(check_doc.inline_shapes)}"
    )

    finalize_live_in_word(DOCX_PATH)


if __name__ == "__main__":
    main()
