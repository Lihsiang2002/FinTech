"""「聽音辨勢」美股法說會多模態量化預測與回測系統——可編輯 PowerPoint 簡報生成引擎。

依 `presentation_plan.md` 藍圖產出 16:9 寬螢幕簡報（18 頁主簡報 + 4 頁 Backup 防禦頁）：
- 全數採用可直接在 PowerPoint 內編輯的原生圖形、卡片、表格與文字方塊
- 嚴格保持所有實驗結果圖原始長寬比（零變形），並預裁切高密度多子圖提升可讀性
- 每頁皆內嵌分組口頭講稿（Speaker Notes）與 6 階段進度膠囊導覽列
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from src.config import (
    PRESENTATION_PPTX_PATH,
    SLIDE_FIGURES_DIR,
    STAGE5_FIGURES_DIR,
)


# ==================== 設計系統與單一視覺設定 ====================
@dataclass(frozen=True)
class Theme:
    """與最終正式報告（final_project_report.tex）100% 一致之色彩與版面規範。"""

    slide_w: float = 13.333
    slide_h: float = 7.500
    margin_x: float = 0.48
    content_w: float = 12.373

    font_cjk: str = "Microsoft JhengHei"
    font_latin: str = "Calibri"

    navy: RGBColor = RGBColor(18, 46, 82)         # #122E52 主色深海藍
    slate: RGBColor = RGBColor(44, 82, 138)       # #2C528A 輔色石板藍
    teal: RGBColor = RGBColor(18, 112, 108)       # #12706C 青綠（AI 語義/波動）
    green: RGBColor = RGBColor(28, 118, 72)       # #1C7648 翠綠（正向/冠軍）
    red: RGBColor = RGBColor(170, 36, 36)         # #AA2424 磚紅（警示/失敗）
    amber: RGBColor = RGBColor(176, 110, 16)      # #B06E10 琥珀（重點/隔離期）

    light_bg: RGBColor = RGBColor(245, 248, 252)  # #F5F8FC
    green_bg: RGBColor = RGBColor(241, 250, 245)  # #F1FAF5
    teal_bg: RGBColor = RGBColor(239, 249, 248)   # #EFF9F8
    warm_bg: RGBColor = RGBColor(255, 249, 239)   # #FFF9EF
    red_bg: RGBColor = RGBColor(254, 244, 244)    # #FEF4F4
    soft_gray: RGBColor = RGBColor(235, 240, 246) # #EBF0F6

    border: RGBColor = RGBColor(200, 210, 224)    # #C8D2E0
    muted: RGBColor = RGBColor(95, 105, 120)      # #5F6978
    dark: RGBColor = RGBColor(27, 36, 48)         # #1B2430
    white: RGBColor = RGBColor(255, 255, 255)


THEME = Theme()

STAGE_PILLS: Tuple[str, ...] = (
    "①資料基盤",
    "②防洩漏淨化",
    "③AI語義",
    "④跨尺度建模",
    "⑤策略回測",
    "⑥顯著性驗證",
)


# ==================== 圖片預裁切工具 ====================
def prepare_slide_figures() -> dict[str, Path]:
    """檢查原始實驗圖表並產出簡報專用裁切圖（不修改 outputs/figures 原圖）。"""
    SLIDE_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    required_figs = {
        "macro_cycle": STAGE5_FIGURES_DIR / "fig_stage3_macro_cycle.png",
        "horizon_2x2": STAGE5_FIGURES_DIR / "fig_5d_vs_20d_prediction.png",
        "vol_compare": STAGE5_FIGURES_DIR / "fig_rep3_5d_vs_20d_vol_compare.png",
        "case_studies": STAGE5_FIGURES_DIR / "fig8_case_studies_actual_vs_pred.png",
        "frontier": STAGE5_FIGURES_DIR / "fig_s6rep_1_all_strategies_frontier.png",
        "long_only": STAGE5_FIGURES_DIR / "fig_stage6_long_only_vs_spy.png",
        "risk_cm_a": STAGE5_FIGURES_DIR / "fig_stage6_risk_cm_styleA_severity.png",
        "vix_cost_beta": STAGE5_FIGURES_DIR / "fig_s6rep_4_vix_cost_and_beta.png",
        "stat_sig": STAGE5_FIGURES_DIR / "fig_stage6_stat_significance.png",
        "thresh_rob": STAGE5_FIGURES_DIR / "fig_stage6_threshold_robustness_p80_p85_p90.png",
        "risk_cm_b": STAGE5_FIGURES_DIR / "fig_stage6_risk_cm_styleB_roc_p65.png",
        "beta_neutral": STAGE5_FIGURES_DIR / "fig_stage6_revised_beta_neutral.png",
        "treeshap_vol": STAGE5_FIGURES_DIR / "fig5_treeshap_volatility.png",
    }
    for name, path in required_figs.items():
        if not path.exists():
            raise FileNotFoundError(f"缺少必要實驗圖表 ({name}): {path}")

    # 從 2x2 的 fig_5d_vs_20d_prediction.png 精準裁切 (a) 與 (d) 組成寬幅雙圖
    src_img = Image.open(required_figs["horizon_2x2"]).convert("RGB")
    panel_a = src_img.crop((0, 0, 1138, 786))
    panel_d = src_img.crop((1138, 786, src_img.width, src_img.height))
    target_h = max(panel_a.height, panel_d.height)
    gap_px = 36
    composite = Image.new("RGB", (panel_a.width + gap_px + panel_d.width, target_h), (255, 255, 255))
    composite.paste(panel_a, (0, (target_h - panel_a.height) // 2))
    composite.paste(panel_d, (panel_a.width + gap_px, (target_h - panel_d.height) // 2))

    horizon_ad_path = SLIDE_FIGURES_DIR / "fig_p9_horizon_ad.png"
    composite.save(horizon_ad_path, format="PNG")
    required_figs["horizon_ad"] = horizon_ad_path
    return required_figs


# ==================== 低階繪圖與排版原語 ====================
def _set_run_font(
    run,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """設定中英雙語字體（Microsoft JhengHei + Calibri），確保 Windows/Mac 皆清晰。"""
    font = run.font
    font.name = THEME.font_cjk
    font.size = Pt(size_pt)
    font.bold = bold
    font.italic = italic
    font.color.rgb = color

    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set("typeface", THEME.font_cjk)
    latin = rpr.find(qn("a:latin"))
    if latin is None:
        latin = OxmlElement("a:latin")
        rpr.append(latin)
    latin.set("typeface", THEME.font_latin)


def _set_cell_margins(cell, l_in: float = 0.08, r_in: float = 0.08, t_in: float = 0.04, b_in: float = 0.04) -> None:
    cell.margin_left = Inches(l_in)
    cell.margin_right = Inches(r_in)
    cell.margin_top = Inches(t_in)
    cell.margin_bottom = Inches(b_in)


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: Optional[RGBColor] = None,
    line_color: Optional[RGBColor] = None,
    line_pt: float = 1.0,
    rounded: bool = False,
    radius: float = 0.08,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and shape.adjustments:
        shape.adjustments[0] = radius
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_arrow_right(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    color: RGBColor,
):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_arrow_down(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    color: RGBColor,
):
    shape = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    size_pt: float = 13.0,
    color: RGBColor = THEME.dark,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = text
        _set_run_font(run, size_pt=size_pt, color=color, bold=bold)
    return box


def add_rich_paragraphs(
    tf,
    items: Sequence[Sequence[Tuple[str, bool, Optional[RGBColor]]]],
    size_pt: float = 12.0,
    default_color: RGBColor = THEME.dark,
    space_after_pt: float = 4.0,
    line_spacing: float = 1.16,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    bullet_prefix: str = "",
) -> None:
    """在指定 text_frame 寫入多段可混排粗體與強調色之文字。"""
    for idx, segments in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after_pt)
        p.line_spacing = line_spacing
        if bullet_prefix:
            r_pre = p.add_run()
            r_pre.text = bullet_prefix
            _set_run_font(r_pre, size_pt=size_pt, color=THEME.slate, bold=True)
        for txt, is_bold, col in segments:
            run = p.add_run()
            run.text = txt
            _set_run_font(run, size_pt=size_pt, color=col or default_color, bold=is_bold)


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_items: Sequence[Sequence[Tuple[str, bool, Optional[RGBColor]]]],
    accent: RGBColor = THEME.navy,
    bg: RGBColor = THEME.light_bg,
    border_color: Optional[RGBColor] = None,
    title_pt: float = 13.0,
    body_pt: float = 11.2,
    bullet_prefix: str = "",
    space_after_pt: float = 3.5,
):
    """含左側色條之專業資訊卡片（完全可編輯原生形狀）。"""
    add_rect(
        slide, x, y, w, h,
        fill_color=bg,
        line_color=border_color or THEME.border,
        line_pt=0.9,
        rounded=True,
        radius=0.06,
    )
    add_rect(slide, x, y + 0.08, 0.075, h - 0.16, fill_color=accent, line_color=None, rounded=False)

    tb = add_textbox(slide, x + 0.14, y + 0.07, w - 0.22, 0.30, title, size_pt=title_pt, color=accent, bold=True)
    _ = tb
    body_box = slide.shapes.add_textbox(Inches(x + 0.14), Inches(y + 0.36), Inches(w - 0.22), Inches(h - 0.42))
    tf = body_box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    add_rich_paragraphs(
        tf,
        body_items,
        size_pt=body_pt,
        default_color=THEME.dark,
        space_after_pt=space_after_pt,
        line_spacing=1.15,
        bullet_prefix=bullet_prefix,
    )


def add_kpi_tile(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    big_num: str,
    subline: str,
    accent: RGBColor,
    bg: RGBColor,
    num_pt: float = 28.0,
) -> None:
    """高衝擊大數字 KPI 卡片。"""
    add_rect(slide, x, y, w, h, fill_color=bg, line_color=accent, line_pt=1.35, rounded=True, radius=0.08)
    add_rect(slide, x + 0.14, y, w - 0.28, 0.065, fill_color=accent, line_color=None)
    add_textbox(slide, x + 0.10, y + 0.14, w - 0.20, 0.30, label, size_pt=11.5, color=accent, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(slide, x + 0.06, y + 0.46, w - 0.12, 0.56, big_num, size_pt=num_pt, color=accent, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(slide, x + 0.10, y + 1.06, w - 0.20, h - 1.12, subline, size_pt=10.5, color=THEME.dark, bold=False, align=PP_ALIGN.CENTER, line_spacing=1.18)


def add_picture_fit(
    slide,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    border: bool = True,
) -> Tuple[float, float, float, float]:
    """嚴格保持原始長寬比將圖片置中放入指定框架內（零拉伸變形）。"""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / px_h
    if box_w / box_h > ratio:
        draw_h = box_h
        draw_w = draw_h * ratio
    else:
        draw_w = box_w
        draw_h = draw_w / ratio

    draw_x = box_x + (box_w - draw_w) / 2.0
    draw_y = box_y + (box_h - draw_h) / 2.0

    if border:
        pad = 0.03
        add_rect(
            slide,
            draw_x - pad,
            draw_y - pad,
            draw_w + 2 * pad,
            draw_h + 2 * pad,
            fill_color=THEME.white,
            line_color=THEME.border,
            line_pt=0.75,
            rounded=False,
        )

    slide.shapes.add_picture(str(img_path), Inches(draw_x), Inches(draw_y), width=Inches(draw_w), height=Inches(draw_h))
    return draw_x, draw_y, draw_w, draw_h


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    highlight_rows: Sequence[int] = (),
    header_pt: float = 10.5,
    cell_pt: float = 10.2,
) -> None:
    """產出乾淨專業金融報表風原生表格。"""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    for c_idx, cw in enumerate(col_widths):
        table.columns[c_idx].width = Inches(cw)

    # Header row
    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = THEME.navy
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        _set_cell_margins(cell, 0.06, 0.06, 0.04, 0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        _set_run_font(run, size_pt=header_pt, color=THEME.white, bold=True)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        is_hi = r_idx in highlight_rows
        row_bg = THEME.green_bg if is_hi else (THEME.white if r_idx % 2 == 0 else THEME.light_bg)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(cell, 0.06, 0.06, 0.03, 0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            txt_color = THEME.navy if (is_hi and c_idx == 0) else (THEME.green if (is_hi and c_idx >= 2) else THEME.dark)
            _set_run_font(run, size_pt=cell_pt, color=txt_color, bold=is_hi or c_idx == 0)


def add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


# ==================== 共通頁首（含 6 階段進度列）與頁尾 ====================
def setup_content_slide(
    prs: Presentation,
    tag: str,
    title: str,
    page_label: str,
    active_stage: Optional[int] = None,
    tag_color: RGBColor = THEME.slate,
    notes: str = "",
):
    """建立標準內容投影片，含頂部標籤、6 階段進度膠囊、Assertion-Evidence 標題與頁尾。"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, THEME.white)

    # 頂部微細深藍點綴條
    add_rect(slide, 0.0, 0.0, THEME.slide_w, 0.07, fill_color=THEME.navy, line_color=None)

    # 左上角單元標籤膠囊
    tag_w = max(1.45, min(3.2, 0.14 * len(tag) + 0.50))
    pill = add_rect(slide, THEME.margin_x, 0.18, tag_w, 0.30, fill_color=tag_color, line_color=None, rounded=True, radius=0.35)
    tf_p = pill.text_frame
    tf_p.margin_left = Inches(0.05)
    tf_p.margin_right = Inches(0.05)
    tf_p.margin_top = Inches(0.01)
    tf_p.margin_bottom = Inches(0.01)
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_tag = tf_p.paragraphs[0]
    p_tag.alignment = PP_ALIGN.CENTER
    r_tag = p_tag.add_run()
    r_tag.text = tag
    _set_run_font(r_tag, size_pt=10.0, color=THEME.white, bold=True)

    # 右上角固定 6 階段進度膠囊列（讓觀眾隨時知道處於專案哪個階段）
    if active_stage is not None:
        pill_w = 1.14
        gap = 0.07
        total_w = len(STAGE_PILLS) * pill_w + (len(STAGE_PILLS) - 1) * gap
        start_x = THEME.slide_w - THEME.margin_x - total_w
        for idx, label in enumerate(STAGE_PILLS, start=1):
            is_active = idx == active_stage
            is_done = idx < active_stage
            px = start_x + (idx - 1) * (pill_w + gap)
            bg_c = THEME.navy if is_active else (THEME.teal_bg if is_done else THEME.soft_gray)
            ln_c = THEME.navy if is_active else (THEME.teal if is_done else THEME.border)
            tx_c = THEME.white if is_active else (THEME.teal if is_done else THEME.muted)
            sh = add_rect(slide, px, 0.19, pill_w, 0.28, fill_color=bg_c, line_color=ln_c, line_pt=0.75, rounded=True, radius=0.4)
            tf_s = sh.text_frame
            tf_s.margin_left = Inches(0.02)
            tf_s.margin_right = Inches(0.02)
            tf_s.margin_top = Inches(0.0)
            tf_s.margin_bottom = Inches(0.0)
            tf_s.vertical_anchor = MSO_ANCHOR.MIDDLE
            ps = tf_s.paragraphs[0]
            ps.alignment = PP_ALIGN.CENTER
            rs = ps.add_run()
            rs.text = label
            _set_run_font(rs, size_pt=8.8, color=tx_c, bold=is_active)

    # 主結論標題（單行大標題）
    add_textbox(slide, THEME.margin_x, 0.54, THEME.content_w, 0.52, title, size_pt=20.5, color=THEME.navy, bold=True, valign=MSO_ANCHOR.MIDDLE)

    # 分隔細線
    add_rect(slide, THEME.margin_x, 1.09, THEME.content_w, 0.018, fill_color=THEME.border, line_color=None)

    # 頁尾條
    add_rect(slide, THEME.margin_x, 7.12, THEME.content_w, 0.012, fill_color=THEME.border, line_color=None)
    add_textbox(
        slide, THEME.margin_x, 7.16, 8.8, 0.26,
        "聽音辨勢｜美股法說會多模態量化預測與策略研究（FinTech 第 7 組）",
        size_pt=9.2, color=THEME.muted,
    )
    add_textbox(
        slide, THEME.slide_w - THEME.margin_x - 2.2, 7.16, 2.2, 0.26,
        page_label, size_pt=9.5, color=THEME.navy, bold=True, align=PP_ALIGN.RIGHT,
    )

    if notes:
        add_notes(slide, notes)
    return slide


# ==================== 逐頁建構函式（P1–P18 + B1–B4） ====================
def build_p01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, THEME.navy)

    # 右側幾何聲波／量化裝飾色塊
    add_rect(slide, 10.65, 0.0, 2.683, 7.50, fill_color=RGBColor(26, 61, 104), line_color=None)
    add_rect(slide, 10.65, 0.0, 0.08, 7.50, fill_color=THEME.teal, line_color=None)
    bar_heights = [1.1, 2.1, 3.0, 1.8, 3.7, 2.6, 1.5, 2.9, 1.3]
    for i, bh in enumerate(bar_heights):
        bx = 10.95 + i * 0.24
        by = 3.75 - bh / 2.0
        col = THEME.teal if i % 2 == 0 else RGBColor(54, 150, 112)
        add_rect(slide, bx, by, 0.13, bh, fill_color=col, line_color=None, rounded=True, radius=0.35)

    # Eyebrow 標籤
    eyebrow = add_rect(slide, 0.72, 1.05, 4.70, 0.38, fill_color=THEME.teal, line_color=None, rounded=True, radius=0.4)
    tf_e = eyebrow.text_frame
    tf_e.vertical_anchor = MSO_ANCHOR.MIDDLE
    pe = tf_e.paragraphs[0]
    pe.alignment = PP_ALIGN.CENTER
    re = pe.add_run()
    re.text = "FINTECH 金融科技專題研究｜期末口頭報告"
    _set_run_font(re, size_pt=11.0, color=THEME.white, bold=True)

    # 主標題與副標題
    add_textbox(slide, 0.70, 1.65, 9.6, 1.15, "聽音辨勢：\n美股法說會多模態量化預測與策略研究", size_pt=34.0, color=THEME.white, bold=True, line_spacing=1.18)
    add_textbox(
        slide, 0.72, 3.15, 9.5, 0.80,
        "結合去識別化大型語言模型語氣評分、區段語義偏移與雙尺度波動預警之實證驗證",
        size_pt=16.0, color=RGBColor(206, 221, 238), bold=False, line_spacing=1.25,
    )

    add_rect(slide, 0.72, 4.18, 9.2, 0.025, fill_color=RGBColor(75, 112, 158), line_color=None)

    # 三個研究範圍標章
    meta_cards = [
        ("研究標的與樣本", "120 檔 S&P 500（11 大產業均衡）\n2016–2025 共 4,412 場有效法說會"),
        ("嚴格樣本外考場", "2019–2025 共 3,054 場 OOS\n含 2025 Post-Cutoff 獨立期 223 場"),
        ("研究團隊｜FinTech 第 7 組", "彭莅翔、江孟霖、黃啟銜、黃文妤\n全流程零洩漏・60/60 自動化驗證"),
    ]
    for idx, (m_title, m_body) in enumerate(meta_cards):
        mx = 0.72 + idx * 3.16
        add_rect(slide, mx, 4.52, 2.98, 1.48, fill_color=RGBColor(28, 62, 104), line_color=RGBColor(66, 106, 152), line_pt=1.0, rounded=True, radius=0.08)
        add_textbox(slide, mx + 0.14, 4.64, 2.70, 0.30, m_title, size_pt=11.0, color=RGBColor(138, 224, 214), bold=True)
        add_textbox(slide, mx + 0.14, 4.98, 2.70, 0.90, m_body, size_pt=10.8, color=THEME.white, line_spacing=1.28)

    add_textbox(slide, 0.72, 6.68, 9.0, 0.32, "報告日期：2026 年 12 月  ｜  所有策略皆於可成交價建倉並扣除真實交易成本與 3M 美債利率", size_pt=10.5, color=RGBColor(175, 195, 220))
    add_notes(slide, "[組員 A｜開場 0:00-0:30] 大家好，我們是第 7 組。今天報告的主題是《聽音辨勢》——我們用 AI 聽懂美股法說會的言外之意，並在嚴格零未來洩漏與真實扣費下，驗證它能不能幫我們選到更強的股票、避開暴雷劇震。")


def build_p02_motivation(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "研究動機與痛點",
        "硬財報瞬間定價化為隔夜跳空，真正的超額資訊藏在法說會「言外之意」",
        "2 / 18", active_stage=None, tag_color=THEME.navy,
        notes="[組員 A｜0:30-1:20] 美股市場極度有效率，EPS 一公布幾秒內就反映成散戶與策略買不到的隔夜跳空。但長達近 9,000 字的法說會逐字稿，包含管理層簡報與分析師追問的語氣落差、以及跨季主題轉向，市場需要 2 到 4 週才消化完。我們的核心問題就是：控制住量價與 EPS 後，AI 語義還能帶來真實可交易的價值嗎？",
    )

    # 左欄：傳統硬財報痛點
    add_card(
        slide, 0.48, 1.28, 5.95, 2.85,
        "傳統硬財報數字（EPS / 營收）的兩大限制",
        [
            [("演算法毫秒定價：", True, THEME.red), ("財報一公布，價格跳空在盤後瞬間完成。", False, None)],
            [("無法事前參與：", True, THEME.red), ("隔日開盤／收盤才進場已錯過大部分第一波漲跌。", False, None)],
            [("缺乏前瞻脈絡：", True, THEME.red), ("只看 EPS Beat/Miss，看不出管理層對下季景氣的猶豫、關稅衝擊或庫存警訊。", False, None)],
        ],
        accent=THEME.red, bg=THEME.red_bg, border_color=RGBColor(232, 185, 185),
        title_pt=14.5, body_pt=12.2, bullet_prefix="▪ ", space_after_pt=8.0,
    )

    # 右欄：法說會非結構化語義機會
    add_card(
        slide, 6.90, 1.28, 5.95, 2.85,
        "法說會逐字稿（中位數 ~9,000 字）的兩類深層訊號",
        [
            [("言外之意與臨場破綻：", True, THEME.teal), ("潤飾過的開場簡報（Prepared） vs. 華爾街分析師追問（Q&A）之間的語氣落差、模糊度與迴避態度。", False, None)],
            [("跨季敘事結構轉向：", True, THEME.teal), ("企業討論重心由「擴產成長」悄然轉向「去庫存、關稅、控成本」的隱性語義漂移。", False, None)],
            [("可交易 2–4 週窗口：", True, THEME.green), ("驅動盈餘公告後價格漂移（PEAD）與股價波動放大。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, border_color=RGBColor(168, 214, 212),
        title_pt=14.5, body_pt=12.2, bullet_prefix="▪ ", space_after_pt=8.0,
    )

    add_arrow_right(slide, 6.50, 2.48, 0.34, 0.38, THEME.slate)

    # 核心研究問題框
    add_rect(slide, 0.48, 4.34, 12.373, 1.24, fill_color=THEME.navy, line_color=None, rounded=True, radius=0.08)
    add_textbox(slide, 0.72, 4.44, 11.9, 0.30, "核心研究問題（Research Question）", size_pt=11.5, color=RGBColor(138, 224, 214), bold=True)
    add_textbox(
        slide, 0.72, 4.76, 11.9, 0.72,
        "在嚴格控制過去量價動能與硬財報盈餘驚喜（EPS SUE）、且零未來資料洩漏的前提下，利用 AI 萃取法說會語氣與跨季語義偏移，能否對「事後超額報酬選股」與「波動率風險預警」產生具統計顯著性與實戰價值的增量貢獻？",
        size_pt=13.5, color=THEME.white, bold=True, line_spacing=1.22,
    )

    # 底部：三大金融 AI 陷阱與本研究對策
    traps = [
        ("防陷阱 1｜未來資料洩漏", "盤後順延 t=0、排除隔夜跳空、Expanding Walk-Forward + 20d 淨空期、Train-Only 標準化", THEME.slate),
        ("防陷阱 2｜LLM 預訓練記憶作弊", "三層確定性去識別化（120 檔別名殘留 0 筆）＋ 保留 2025 Post-Cutoff 獨立考場（223 場）", THEME.teal),
        ("防陷阱 3｜多重檢定與過度擬合", "事前註冊統計檢定（NW-HAC、Block Bootstrap、DSR N=22）、真實 3M 美債與公平基準對照", THEME.amber),
    ]
    for idx, (t_head, t_desc, col) in enumerate(traps):
        tx = 0.48 + idx * 4.20
        add_card(
            slide, tx, 5.76, 3.98, 1.22, t_head,
            [[(t_desc, False, THEME.dark)]],
            accent=col, bg=THEME.light_bg, title_pt=11.8, body_pt=10.3,
        )


def build_p03_roadmap_kpi(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "專案全景總覽",
        "六階段全閉環實證架構與四大核心成績單（Bottom Line Up Front）",
        "3 / 18", active_stage=None, tag_color=THEME.navy,
        notes="[組員 A｜1:20-2:10] 在進入細節前，先給各位一張全專案地圖與最終成績單。我們完整走完六大階段：從資料基盤、防洩漏淨化、雙軌 AI 語義、跨尺度建模，到多引擎策略回測與最嚴格的顯著性稽核。四個關鍵數字請大家先記住：$4.97 總費用、20 日選股 ICIR +44%、波動預警 AUC 0.843、雙旗艦在真實美債利率下皆達 CAPM alpha 5% 顯著。",
    )

    add_textbox(slide, 0.48, 1.20, 12.37, 0.30, "一、全專案六階段實驗地圖（每頁右上角皆同步標示當前進度）", size_pt=12.5, color=THEME.slate, bold=True)

    stages_info = [
        ("① 資料基盤", "Stage 0–1", "120 檔 S&P 500\n11 大產業均衡\n10 年價量＋EPS", THEME.navy),
        ("② 防洩漏淨化", "Stage 2", "簡報/Q&A 99.0%\n三層去識別 0 殘留\n排除隔夜跳空", THEME.slate),
        ("③ AI 語義層", "Stage 3A/3B", "LLM 語氣 15 維\nEmbed 偏移 8+8 維\n總費僅 $4.97", THEME.teal),
        ("④ 跨尺度建模", "Stage 4–5", "7 折 Walk-Forward\n20d 報酬 Ridge\n5d/20d 波動預警", THEME.green),
        ("⑤ 策略回測", "Stage 6A", "22 組效率前緣\n失敗診斷大逆轉\n雙冠軍分流", THEME.amber),
        ("⑥ 顯著性驗證", "Stage 6B", "劇震 Recall 79.2%\n真實 3M 美債口徑\n60/60 檢核通過", THEME.red),
    ]
    box_w = 1.88
    arrow_w = 0.21
    for i, (st_name, st_tag, st_body, st_col) in enumerate(stages_info):
        sx = 0.48 + i * (box_w + arrow_w)
        add_rect(slide, sx, 1.56, box_w, 2.38, fill_color=THEME.light_bg, line_color=st_col, line_pt=1.35, rounded=True, radius=0.08)
        hdr = add_rect(slide, sx, 1.56, box_w, 0.56, fill_color=st_col, line_color=None, rounded=True, radius=0.08)
        tf_h = hdr.text_frame
        tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
        ph = tf_h.paragraphs[0]
        ph.alignment = PP_ALIGN.CENTER
        rh = ph.add_run()
        rh.text = f"{st_name}\n{st_tag}"
        _set_run_font(rh, size_pt=10.5, color=THEME.white, bold=True)
        add_textbox(slide, sx + 0.08, 2.22, box_w - 0.16, 1.62, st_body, size_pt=10.6, color=THEME.dark, align=PP_ALIGN.CENTER, line_spacing=1.32)
        if i < len(stages_info) - 1:
            add_arrow_right(slide, sx + box_w + 0.03, 2.58, 0.15, 0.28, THEME.slate)

    add_textbox(slide, 0.48, 4.18, 12.37, 0.30, "二、2019–2025 嚴格樣本外（3,054 場法說會）四大核心實證成果", size_pt=12.5, color=THEME.slate, bold=True)

    kpis = [
        ("去識別化雙軌語義引擎", "$4.97 USD", "4,412 場 100% 零失敗\nLLM 重測信度 ρ = 0.992\n盲測重現 10 年三大總經轉折", THEME.navy, THEME.light_bg),
        ("20 日超額報酬選股", "ICIR +44%", "26 季 RankIC 跨入 5% 顯著\n(M2 p = 0.030, M3 p = 0.024)\n跨季 IC 波動收斂 23% (p = 0.0002)", THEME.green, THEME.green_bg),
        ("雙尺度波動風險預警", "AUC 0.843", "20d V3 DeLong p < 0.00001\n候選池極端劇震捕獲 79.2%\n致命嚴重漏報全期僅 1.5%", THEME.teal, THEME.teal_bg),
        ("真實 3M 美債下雙旗艦", "CAPM α +6.7%", "多頭旗艦 SR 1.10 (p = 0.004)\nMDD 腰斬至 -15.51%｜2022 +15.4%\n中性旗艦 SR 0.95 (β = +0.018)", THEME.red, THEME.warm_bg),
    ]
    kw = 2.94
    kgap = 0.204
    for i, (k_lbl, k_num, k_sub, k_acc, k_bg) in enumerate(kpis):
        add_kpi_tile(slide, 0.48 + i * (kw + kgap), 4.54, kw, 2.40, k_lbl, k_num, k_sub, k_acc, k_bg, num_pt=26.5)


def build_p04_stage01_data(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "Stage 0–1｜資料基盤",
        "橫跨 11 大 GICS 產業均衡遴選 120 檔 S&P 500，整合五大資料源",
        "4 / 18", active_stage=1, tag_color=THEME.navy,
        notes="[組員 A｜2:10-2:55] 首先進入第一階段資料基盤。很多美股研究只跑科技巨頭，容易把科技板塊 Beta 誤當成策略能力；我們特別從 GICS 全部 11 大產業均衡選出 120 檔 S&P 500 成分股，涵蓋 10 年共 4,478 場法說會，並整合除權息還原股價、S&P 500/VIX、官方 NYSE 日曆與分析師共識 EPS 驚喜，配對率高達 97.9%。",
    )

    # 左側：五大資料源匯流結構（原生形狀）
    add_textbox(slide, 0.48, 1.24, 7.2, 0.30, "五大異質資料源整合架構（2016–2025 唯讀原始層 01_raw）", size_pt=13.0, color=THEME.navy, bold=True)
    sources = [
        ("1. 法說會逐字稿（Hugging Face）", "120 檔 S&P 500、4,478 場原始文本，中位數近 9,000 字", THEME.navy, THEME.light_bg),
        ("2. 個股日頻還原行情（yfinance）", "359,040 筆除權息還原日線（auto_adjust=True），銜接 10 組更名（如 FB→META）", THEME.slate, THEME.light_bg),
        ("3. 總經與恐慌指標（Macro / VIX）", "S&P 500 大盤基準、VIX 恐慌指數與 3 個月美國國庫券利率（^IRX）", THEME.teal, THEME.teal_bg),
        ("4. 官方交易所日曆（NYSE Calendar）", "精確涵蓋休市日與 26 個半日市，確保事件交易日 t=0 零誤差對齊", THEME.green, THEME.green_bg),
        ("5. 硬財報共識基準（EPS Surprise）", "分析師共識預期與標準化盈餘驚喜（SUE），全期配對率達 97.9%", THEME.amber, THEME.warm_bg),
    ]
    for idx, (s_title, s_desc, s_acc, s_bg) in enumerate(sources):
        sy = 1.62 + idx * 1.04
        add_card(slide, 0.48, sy, 7.35, 0.92, s_title, [[(s_desc, False, THEME.dark)]], accent=s_acc, bg=s_bg, title_pt=12.0, body_pt=10.5)

    # 右側：3 個大型關鍵統計卡 + 工程紀律框
    add_kpi_tile(slide, 8.15, 1.32, 2.25, 1.72, "產業均衡股票池", "120 檔", "橫跨 GICS 全部\n11 大產業均衡選股", THEME.navy, THEME.light_bg, num_pt=25.0)
    add_kpi_tile(slide, 10.60, 1.32, 2.25, 1.72, "硬財報對照基準", "97.9%", "分析師共識 EPS\nSUE 嚴格配對率", THEME.amber, THEME.warm_bg, num_pt=25.0)
    add_kpi_tile(slide, 8.15, 3.22, 4.70, 1.62, "完整 10 年有效法說會樣本", "4,412 場（98.53%）", "2016–2025 有效覆蓋｜其中 2019–2025 OOS 3,054 場", THEME.teal, THEME.teal_bg, num_pt=24.0)

    add_card(
        slide, 8.15, 5.04, 4.70, 1.88,
        "資料工程三大品質護欄",
        [
            [("代碼更名無斷裂：", True, THEME.navy), ("精準處理 FB→META、ANTM→ELV 等 10 組純更名，剔除併購雜訊。", False, None)],
            [("分層不可變性：", True, THEME.navy), ("01_raw 唯讀保護，異常紀錄採軟刪除標記保留完整稽核軌跡。", False, None)],
            [("統一參數中心：", True, THEME.navy), ("全專案路徑與參數集中於 src/config.py，杜絕硬編碼。", False, None)],
        ],
        accent=THEME.slate, bg=THEME.light_bg, title_pt=12.0, body_pt=10.2, bullet_prefix="• ", space_after_pt=4.0,
    )


def build_p05_stage2_clean_align(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "Stage 2｜防洩漏前處理",
        "雙區段切分、三層確定性去識別化（0 殘留）與嚴格排除隔夜跳空",
        "5 / 18", active_stage=2, tag_color=THEME.slate,
        notes="[組員 A｜2:55-3:45] 為了杜絕 LLM 靠背題作弊與未來價格洩漏，Stage 2 我們設下兩道硬護欄。第一道是講者切分簡報與 Q&A，並用專屬字典把公司名、高管名與年份全數遮蔽，120 檔別名殘留 0 筆。第二道是時間對齊：64.1% 的法說會在盤中或盤後召開，我們一律保守順延到下一個交易日 t=0 收盤才進場，完全排除無法參與的隔夜跳空。接下來交給 [組員 B] 說明 AI 語義引擎！",
    )

    # 左上：護欄 1（文本去識別化）
    add_card(
        slide, 0.48, 1.26, 6.02, 2.55,
        "護欄 1｜簡報/Q&A 切分＋三層去識別化（防 LLM 記憶作弊）",
        [
            [("雙區段切分成功率 99.02%：", True, THEME.teal), ("分離開場簡報（Prepared）與分析師問答（Q&A），保留結構訊號。", False, None)],
            [("三層確定性遮蔽：", True, THEME.teal), ("① 公司/品牌名 ② 高管/分析師姓名 ③ 年份與季度（保留金額與成長率數字）。", False, None)],
            [("全量稽核零漏洞：", True, THEME.green), ("120 檔核心別名殘留 ", False, None), ("0 筆", True, THEME.green), ("，人工抽檢 100% 通過。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, title_pt=12.0, body_pt=11.0, bullet_prefix="▪ ", space_after_pt=5.0,
    )
    # 去識別化範例條
    ex_bar = add_rect(slide, 0.66, 3.24, 5.66, 0.44, fill_color=THEME.white, line_color=THEME.teal, line_pt=0.9, rounded=True, radius=0.15)
    tf_ex = ex_bar.text_frame
    tf_ex.vertical_anchor = MSO_ANCHOR.MIDDLE
    add_rich_paragraphs(
        tf_ex,
        [[("範例：", True, THEME.teal), ("Apple / Tim Cook / Q3 2024 營收成長 12%  →  ", False, THEME.muted), ("[COMPANY] / [EXEC] / [PERIOD] 營收成長 12%", True, THEME.navy)]],
        size_pt=9.8, space_after_pt=0, align=PP_ALIGN.CENTER,
    )

    # 右上：護欄 2（可交易時間對齊）
    add_card(
        slide, 6.83, 1.26, 6.02, 2.55,
        "護欄 2｜美東時間逆向驗證 ＋ 保守順延對齊（防隔夜跳空洩漏）",
        [
            [("逆向驗證交易所時區：", True, THEME.navy), ("法說會時間戳高峰精準落於美東 17:00（盤後）與 08:30（盤前）。", False, None)],
            [("64.1% 盤中／盤後保守順延：", True, THEME.red), ("無法在當日收盤前完整取得逐字稿者，一律延至次交易日 t=0。", False, None)],
            [("雙重可交易口徑驗證：", True, THEME.green), ("主回測於 Close(t=0) 建倉，並於 Stage 6 另測徹底移除收盤特徵之 Open(t=0) 進場。", False, None)],
        ],
        accent=THEME.navy, bg=THEME.light_bg, title_pt=12.8, body_pt=11.0, bullet_prefix="▪ ", space_after_pt=5.0,
    )

    # 下半部：單一法說會微觀零洩漏時間軸（原生可編輯圖）
    add_rect(slide, 0.48, 4.02, 12.373, 2.94, fill_color=THEME.white, line_color=THEME.border, line_pt=1.0, rounded=True, radius=0.05)
    add_textbox(slide, 0.68, 4.12, 11.9, 0.30, "單一法說會事件微觀零洩漏時間軸（Point-in-Time Alignment）", size_pt=12.5, color=THEME.navy, bold=True)

    # 主時間軸線
    add_rect(slide, 0.78, 5.42, 11.65, 0.045, fill_color=THEME.navy, line_color=None)
    add_arrow_right(slide, 12.38, 5.33, 0.25, 0.22, THEME.navy)

    # 三個時間段色塊
    segs = [
        (0.84, 3.45, "事前特徵視窗", "動能 / 波動 / Beta / SUE\n嚴格截斷至 Close(t-1)", THEME.navy, THEME.light_bg),
        (4.55, 2.65, "隔夜跳空區", "硬財報瞬間定價\n完全排除・不計報酬", THEME.amber, THEME.warm_bg),
        (7.46, 4.82, "可交易持有與事後標籤期（t+1 ~ t+20）", "自 Close(t=0) 真實可成交價建倉\n計算 20 日超額報酬與 5d / 20d 已實現波動率", THEME.green, THEME.green_bg),
    ]
    for sx, sw, stitle, ssub, sacc, sbg in segs:
        add_rect(slide, sx, 4.92, sw, 1.05, fill_color=sbg, line_color=sacc, line_pt=1.3, rounded=True, radius=0.08)
        add_textbox(slide, sx + 0.06, 4.98, sw - 0.12, 0.30, stitle, size_pt=11.5, color=sacc, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, sx + 0.06, 5.30, sw - 0.12, 0.62, ssub, size_pt=10.0, color=THEME.dark, align=PP_ALIGN.CENTER, line_spacing=1.2)

    # 關鍵事件標記針
    add_rect(slide, 4.41, 4.52, 0.03, 1.75, fill_color=THEME.red, line_color=None)
    p_call = add_rect(slide, 3.12, 6.24, 2.62, 0.56, fill_color=THEME.red_bg, line_color=THEME.red, line_pt=1.0, rounded=True, radius=0.12)
    add_textbox(slide, 3.16, 6.28, 2.54, 0.48, "盤後法說會 (64.1%)\n保守順延至次交易日 t=0", size_pt=9.6, color=THEME.red, bold=True, align=PP_ALIGN.CENTER)

    add_rect(slide, 7.32, 4.48, 0.03, 1.78, fill_color=THEME.green, line_color=None)
    add_rect(slide, 6.25, 4.42, 2.15, 0.40, fill_color=THEME.green, line_color=None, rounded=True, radius=0.2)
    add_textbox(slide, 6.28, 4.46, 2.09, 0.32, "Close(t=0) 實際建倉點", size_pt=10.2, color=THEME.white, bold=True, align=PP_ALIGN.CENTER)


def build_p06_stage3_arch(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "Stage 3｜雙軌 AI 語義引擎",
        "僅花 $4.97 建置雙軌 AI 語義引擎，正交互補捕捉「語氣」與「話題轉向」",
        "6 / 18", active_stage=3, tag_color=THEME.teal,
        notes="[組員 B｜3:45-4:40] 拿到去識別化逐字稿後，我們採用『先小樣本煙霧測試、再 Batch 全量』的工程紀律，總共只花了 $4.97 美元就跑完 4,412 場。我們設計兩套完全正交的語義引擎：左邊用 gpt-4o-mini 輸出 0-100 精細語氣評分，重測信度高達 0.992；中間用 Embedding 向量算跨季餘弦偏移與 SVD 主軸。兩者相關係數不超過 0.141，完美互補！",
    )

    # 三軌輸入並排卡片
    tracks = [
        (
            "軌 1｜LLM 抽象語氣引擎",
            "gpt-4o-mini（總費 $4.41）",
            [
                [("0–100 精細解耦量表：", True, THEME.teal), ("經 Pilot 升級（淘汰 1–5 粗分），獨立評分簡報與 Q&A 樂觀度、語氣落差、模糊/迴避度與財測方向。", False, None)],
                [("輸出 15 維語氣特徵：", True, THEME.navy), ("含跨季差分；30 場重測信度 Spearman ", False, None), ("ρ = 0.9920", True, THEME.green), ("，全量 100% 零失敗。", False, None)],
                [("Post-Cutoff 隔離：", True, THEME.amber), ("保留知識截止日後之 2025 年 1–5 月（223 場）作獨立考場。", False, None)],
            ],
            THEME.teal, THEME.teal_bg,
        ),
        (
            "軌 2｜區段 Embedding 偏移引擎",
            "text-embedding-3-small（總費 $0.514）",
            [
                [("零截斷 8,824 筆向量：", True, THEME.slate), ("對簡報與 Q&A 加權產出 1,536 維單位向量，完整保留全文資訊。", False, None)],
                [("8 維 Point-in-Time 距離：", True, THEME.navy), ("場內背離、QoQ、YoY、過去四季質心偏移（嚴禁混入當季與未來）。", False, None)],
                [("8 維語義主軸（SVD）：", True, THEME.green), ("於各滾動訓練視窗內降維抽取方向性主題結構。", False, None)],
            ],
            THEME.slate, THEME.light_bg,
        ),
        (
            "軌 3｜價量微結構與硬財報基準",
            "嚴格截斷至 Close(t-1) / Close(t=0)",
            [
                [("控制既有市場資訊：", True, THEME.amber), ("過去動能、回撤、60d Beta、Amihud 流動性、大盤與 VIX 狀態。", False, None)],
                [("硬財報盈餘驚喜：", True, THEME.navy), ("分析師共識 EPS SUE（97.9% 覆蓋），確保語義貢獻獨立於財報數字。", False, None)],
                [("13 項短週期波動微結構：", True, THEME.green), ("5 日真實震幅、跳空幅度、事件日量能等，大幅拉升波動預警力。", False, None)],
            ],
            THEME.amber, THEME.warm_bg,
        ),
    ]
    tw = 3.96
    tgap = 0.246
    for i, (t_title, t_sub, t_items, t_acc, t_bg) in enumerate(tracks):
        tx = 0.48 + i * (tw + tgap)
        add_rect(slide, tx, 1.26, tw, 3.05, fill_color=t_bg, line_color=t_acc, line_pt=1.3, rounded=True, radius=0.06)
        hdr = add_rect(slide, tx, 1.26, tw, 0.62, fill_color=t_acc, line_color=None, rounded=True, radius=0.06)
        tf_h = hdr.text_frame
        tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
        add_rich_paragraphs(
            tf_h,
            [[(t_title, True, THEME.white)], [(t_sub, False, RGBColor(232, 244, 250))]],
            size_pt=11.0, space_after_pt=1.0, align=PP_ALIGN.CENTER,
        )
        b = slide.shapes.add_textbox(Inches(tx + 0.12), Inches(1.94), Inches(tw - 0.24), Inches(2.30))
        tf_b = b.text_frame
        tf_b.word_wrap = True
        add_rich_paragraphs(tf_b, t_items, size_pt=10.4, space_after_pt=5.0, line_spacing=1.16, bullet_prefix="• ")
        add_arrow_down(slide, tx + tw / 2 - 0.14, 4.37, 0.28, 0.25, t_acc)

    # 匯流與 Fit on Train Only 紅框
    add_rect(slide, 0.48, 4.68, 12.373, 0.96, fill_color=THEME.red_bg, line_color=THEME.red, line_pt=1.35, rounded=True, radius=0.08)
    add_textbox(
        slide, 0.66, 4.74, 12.0, 0.30,
        "多模態特徵匯流（最高 86 維）與滾動訓練視窗內擬合（Fit on Train Only・嚴守 20d / 5d Purge Gap）",
        size_pt=12.2, color=THEME.red, bold=True, align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide, 0.66, 5.10, 12.0, 0.42,
        "[ 極值截斷與缺值填補 ]   →   [ Z-Score 標準化 ]   →   [ Embedding 8 維 SVD 主軸 ]   ｜   雙軌語義高度正交：全部相關係數 |ρ| ≤ 0.141",
        size_pt=11.2, color=THEME.dark, bold=True, align=PP_ALIGN.CENTER,
    )

    add_arrow_down(slide, 3.45, 5.68, 0.28, 0.22, THEME.green)
    add_arrow_down(slide, 9.58, 5.68, 0.28, 0.22, THEME.teal)

    # 雙任務輸出卡
    add_card(
        slide, 0.48, 5.95, 5.95, 1.02,
        "任務 A 輸出：預期 20 日超額報酬 r̂_20d（強正則 L2-Ridge M2）",
        [[("壓制低訊噪比雜訊 → 導入 Stage 6 引擎 1 篩選 Top 20% 多頭候選池（679 筆）。", False, THEME.dark)]],
        accent=THEME.green, bg=THEME.green_bg, title_pt=11.8, body_pt=10.5,
    )
    add_card(
        slide, 6.90, 5.95, 5.95, 1.02,
        "任務 B 輸出：5d / 20d 預期波動率 σ̂_5d, σ̂_20d（V3 + S3）",
        [[("對數目標＋Jensen 修正 → 導入 Stage 6 引擎 3 執行風險預警與溫和縮倉。", False, THEME.dark)]],
        accent=THEME.teal, bg=THEME.teal_bg, title_pt=11.2, body_pt=10.5,
    )


def build_p07_stage3_macro(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 3｜語義探索實證",
        "完全遮蔽公司與年份後，雙軌 AI 仍盲測精準重現 10 年三大總經轉折",
        "7 / 18", active_stage=3, tag_color=THEME.teal,
        notes="[組員 B｜4:40-5:35] 在還沒丟進股價預測模型前，我們先做了一場『盲測健檢』——看看遮掉年份與公司名後，AI 到底有沒有真的讀懂經濟。結果非常驚人：左圖 LLM 語氣準確抓出 2020 疫情最低谷與最高模糊度、2021 復甦最高峰；右圖無監督 Embedding 則在 2025 年關稅劇變創下 10 年最高敘事偏移 0.1229。這證明語義訊號絕對不是雜訊！",
    )

    # 主圖
    add_picture_fit(slide, figs["macro_cycle"], 0.48, 1.22, 12.373, 4.08, border=True)

    # 底部三張洞察卡
    cards = [
        (
            "量化管理層「報喜不報憂」",
            [[("開場簡報均分 ", False, None), ("68.39", True, THEME.navy), (" → 進入 Q&A 被追問後滑落至 ", False, None), ("59.75", True, THEME.red), ("（平均落差 ", False, None), ("-8.65 分", True, THEME.red), ("），且跨產業呈現合理光譜。", False, None)]],
            THEME.navy, THEME.light_bg,
        ),
        (
            "盲測同步捕捉三大總經拐點",
            [[("2020 疫情", True, THEME.red), ("（樂觀 64.36 最低、模糊 48.46 最高）、", False, None), ("2021 繁榮", True, THEME.green), ("（樂觀 71.01 峰值）、", False, None), ("2025 關稅劇變", True, THEME.amber), ("（YoY 偏移 0.1229 創 10 年新高）。", False, None)]],
            THEME.amber, THEME.warm_bg,
        ),
        (
            "商業本質保真與高度正交",
            [[("遮蔽別名後同公司跨季相似度仍達 ", False, None), ("0.910–0.935", True, THEME.teal), ("；兩套引擎相關全數 ", False, None), ("|ρ| ≤ 0.141", True, THEME.teal), ("，「語氣」與「話題」互補不重複。", False, None)]],
            THEME.teal, THEME.teal_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.42, cw, 1.56, ct, cbody, accent=cacc, bg=cbg, title_pt=12.0, body_pt=10.6)


def build_p08_stage45_walkforward(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "Stage 4–5｜驗證與建模原則",
        "7 折 Expanding Walk-Forward 零洩漏架構 ＋「任務分離」最優建模原則",
        "8 / 18", active_stage=4, tag_color=THEME.green,
        notes="[組員 B｜5:35-6:25] 進入 Stage 4–5 建模階段。左邊是我們的 7 折擴充式滾動驗證時間軸，每一折在訓練與測試之間都留有硬性 20 日或 5 日 Purge Gap 杜絕標籤重疊，並把 2025 年留作完全隔離的 Post-Cutoff 考場。右邊則是我們經跨模型比較確立的『任務分離』原則：報酬訊噪比極低，樹模型嚴重過擬合，必須用強正則 L2-Ridge；波動訊噪比高，則採對數目標加上線性/樹集成。",
    )

    # 左側：7 折 Expanding Walk-Forward 原生圖表
    add_rect(slide, 0.48, 1.24, 7.65, 5.74, fill_color=THEME.white, line_color=THEME.border, line_pt=1.0, rounded=True, radius=0.05)
    add_textbox(slide, 0.66, 1.34, 7.3, 0.34, "7 折擴充式滾動驗證（2019–2025 共 3,054 場 OOS，含 2025 隔離期）", size_pt=12.5, color=THEME.navy, bold=True)

    # 年份表頭
    axis_x0 = 1.88
    yr_step = 0.59
    years = list(range(2016, 2026))
    for idx, yr in enumerate(years):
        ax = axis_x0 + idx * yr_step
        add_textbox(slide, ax - 0.24, 1.76, 0.54, 0.26, str(yr), size_pt=9.5, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
        add_rect(slide, ax, 2.02, 0.01, 4.18, fill_color=THEME.soft_gray, line_color=None)

    # 繪製 7 折色條
    for fold in range(1, 8):
        fy = 2.16 + (fold - 1) * 0.56
        test_yr = 2018 + fold
        end_idx = 2 + fold
        is_post = fold == 7
        lbl = f"Fold {fold} ({test_yr}*)" if is_post else f"Fold {fold} ({test_yr})"
        add_textbox(slide, 0.62, fy + 0.02, 1.20, 0.30, lbl, size_pt=10.0, color=THEME.amber if is_post else THEME.navy, bold=True, align=PP_ALIGN.RIGHT)

        x_train_end = axis_x0 + end_idx * yr_step - 0.11
        x_test_start = axis_x0 + end_idx * yr_step
        x_test_end = axis_x0 + (end_idx + (0.55 if is_post else 1.0)) * yr_step

        add_rect(slide, axis_x0, fy, x_train_end - axis_x0, 0.32, fill_color=THEME.slate, line_color=None, rounded=True, radius=0.15)
        add_rect(slide, x_train_end, fy, x_test_start - x_train_end, 0.32, fill_color=THEME.red, line_color=None)
        add_rect(slide, x_test_start, fy, x_test_end - x_test_start, 0.32, fill_color=THEME.amber if is_post else THEME.green, line_color=None, rounded=True, radius=0.15)
        if is_post:
            add_textbox(slide, x_test_end + 0.05, fy + 0.03, 1.10, 0.26, "223 場隔離", size_pt=8.8, color=THEME.amber, bold=True)

    # 圖例條
    legends = [
        ("擴充式訓練期 (Train-Only Fit)", THEME.slate, 0.72),
        ("Purge Gap", THEME.red, 3.45),
        ("OOS 測試年", THEME.green, 4.82),
        ("2025 Post-Cutoff", THEME.amber, 6.18),
    ]
    for l_txt, l_col, lx in legends:
        add_rect(slide, lx, 6.46, 0.20, 0.18, fill_color=l_col, line_color=None, rounded=True, radius=0.2)
        add_textbox(slide, lx + 0.24, 6.41, 2.45, 0.28, l_txt, size_pt=9.2, color=THEME.dark, bold=True)

    # 右側：特徵消融階梯 + 任務分離卡片
    add_card(
        slide, 8.38, 1.24, 4.47, 1.68,
        "遞進特徵消融階梯（對照純量價基準）",
        [
            [("M0 / V0 / S0：", True, THEME.muted), ("純量價微結構 ＋ EPS SUE 基準", False, None)],
            [("M1 / S1：", True, THEME.slate), ("基準 ＋ LLM 15 維語氣特徵", False, None)],
            [("M2（實戰主力）：", True, THEME.green), ("＋ Embedding 偏移與 8 維 SVD 主軸", False, None)],
            [("M3 / V3 / S3：", True, THEME.teal), ("全多模態 ＋ 語義×量價交互項", False, None)],
        ],
        accent=THEME.navy, bg=THEME.light_bg, title_pt=12.0, body_pt=10.3, space_after_pt=3.0,
    )

    add_card(
        slide, 8.38, 3.08, 4.47, 1.88,
        "任務 A｜超額報酬（低訊噪比 → L2-Ridge）",
        [
            [("樹模型失效：", True, THEME.red), ("淺樹 LightGBM / XGBoost 仍嚴重過擬合（樣本外 RankIC 僅 0.00–0.01）。", False, None)],
            [("強正則勝出：", True, THEME.green), ("L2-Ridge 壓制高維共線變異，20 日 RankIC 穩固於 +0.057 ~ +0.062。", False, None)],
        ],
        accent=THEME.green, bg=THEME.green_bg, title_pt=12.0, body_pt=10.5, bullet_prefix="▪ ", space_after_pt=4.5,
    )

    add_card(
        slide, 8.38, 5.12, 4.47, 1.86,
        "任務 B｜波動率（高訊噪比 → 對數＋集成）",
        [
            [("對數目標＋Jensen 修正：", True, THEME.teal), ("校正指數還原偏差，避免系統性低估尾部風險。", False, None)],
            [("雙尺度最優解：", True, THEME.navy), ("20d 由 Ridge TS-CV（V3）奪冠；5d 由 Ridge＋LGBM＋XGB 集成（S3）稱王。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, title_pt=12.0, body_pt=10.5, bullet_prefix="▪ ", space_after_pt=4.5,
    )


def build_p09_stage5_return(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 5｜任務 A 超額報酬",
        "純量價走短線、AI 語義走中線（20 日），將 26 季選股推入 5% 顯著",
        "9 / 18", active_stage=4, tag_color=THEME.green,
        notes="[組員 B｜6:25-7:20] 看報酬預測最核心的發現！右圖非常戲劇性：純量價（灰虛線）在 10 日見頂就衰退，但加入 AI 語義的多模態模型（藍實線）隨持有期拉長嚴格單調上升，在 20 日全面反超！這代表法說會語義是 2 到 4 週的中慢速訊號。在 20 日上，純量價 26 季 RankIC 其實並不顯著（p=0.118），加入 LLM 與 Embedding 後才跨入 5% 顯著，IC 波動顯著收斂 23%，且最強 Q5 組平均報酬衝到 +1.69%！",
    )

    add_picture_fit(slide, figs["horizon_ad"], 0.48, 1.22, 12.373, 4.02, border=True)

    cards = [
        (
            "發現 1｜時間尺度明顯分化",
            [[("純量價 M0 於 10 日見頂衰退；多模態 M3 之 ICIR 隨期程", False, None), ("單調攀升（5d +0.017 → 10d +0.275 → 20d +0.427）", True, THEME.navy), ("，印證語義屬中慢速基本面訊號。", False, None)]],
            THEME.navy, THEME.light_bg,
        ),
        (
            "發現 2｜跨入 5% 顯著與穩定度躍升",
            [[("20d 26 季 RankIC：M0 不顯著 (p=0.118) → ", False, None), ("M2 (p=0.030) / M3 (p=0.024) 達 5% 顯著", True, THEME.green), ("；跨季 IC 標準差顯著收斂 23% (", False, None), ("p=0.0002", True, THEME.green), ("，ICIR +44%)。", False, None)]],
            THEME.green, THEME.green_bg,
        ),
        (
            "發現 3｜右側強股爆發，鎖定 M2",
            [[("最看多組 Q5 均值由 +1.21% 躍升至 ", False, None), ("M2 的 +1.69%", True, THEME.teal), ("；2025 Post-Cutoff（n=223）全面領先純量價（+0.123 vs. +0.093）→ 選定 ", False, None), ("M2", True, THEME.teal), (" 為主力選股。", False, None)]],
            THEME.teal, THEME.teal_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.36, cw, 1.62, ct, cbody, accent=cacc, bg=cbg, title_pt=12.0, body_pt=10.5)


def build_p10_stage5_volatility(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 5｜任務 B 雙尺度波動預警",
        "補齊短週期微結構後 20d AUC 躍升 0.843，5d 語義顯著降低首週 QLIKE",
        "10 / 18", active_stage=4, tag_color=THEME.teal,
        notes="[組員 B｜7:20-8:10] 再看波動率預警。我們不只預測 20 日中週期波動，也新增 5 日首週衝擊預警。補入 13 項短週期微結構特徵後，20d V3 的高波動 ROC-AUC 從 0.822 躍升至 0.843（DeLong 檢定 p<0.00001），5d S3 對極端劇震（≥60%）捕捉率高達 83.3%。我們也誠實拆解貢獻來源：在 5 日首週衝擊上，多模態語義確實顯著降低了 QLIKE 風險損失（p=0.032）！",
    )

    add_picture_fit(slide, figs["vol_compare"], 0.48, 1.24, 12.373, 3.82, border=True)

    cards = [
        (
            "短週期微結構帶來極顯著躍升",
            [[("納入「5 日高低點真實震幅（單因子第 1 名）」等 13 項特徵後，20d V3 AUC 由 0.822 升至 ", False, None), ("0.8428（DeLong p < 0.00001）", True, THEME.teal), ("，2025 關稅期 QLIKE 大降 25% 至 0.224。", False, None)]],
            THEME.teal, THEME.teal_bg,
        ),
        (
            "極端劇震（≥60% RV）捕捉達 83.3%",
            [[("左圖十分位校準高度貼合真實波動；5d S3 對首週崩盤級劇震捕捉率衝上 ", False, None), ("83.3%", True, THEME.navy), ("，高低風險組真實波動差距達 ", False, None), ("2.45 倍", True, THEME.navy), ("，具高度實務風控價值。", False, None)]],
            THEME.navy, THEME.light_bg,
        ),
        (
            "誠實拆解語義邊際統計貢獻",
            [[("5 日首週衝擊：", True, THEME.green), ("多模態語義對 QLIKE 具 5% 顯著改善（DM p = 0.032），2025 獨立期亦由多模態奪冠。", False, None)],
             [("20 日中週期：", True, THEME.muted), ("升級主力源自短週期微結構（V3 vs V0 未達 5% 顯著），語義扮演劇變期補強。", False, None)]],
            THEME.green, THEME.green_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.20, cw, 1.78, ct, cbody, accent=cacc, bg=cbg, title_pt=12.0, body_pt=10.3)


def build_p11_stage5_cases(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 5｜真實個案直覺",
        "模型命中 SBUX/NVDA 與劇震預警，但單靠報酬模型會踩中 UNH -48.5% 暴雷",
        "11 / 18", active_stage=4, tag_color=THEME.amber,
        notes="[組員 B｜8:10-8:55] 數字講完，看幾個真實美股案例最有感！左圖報酬模型準確抓到星巴克 SBUX +21.7% 大漲、避開 2022 輝達 NVDA -18.1% 下跌；右圖波動模型也精準預警 2020 VLO 與 2025 關稅美光 MU 的百趴劇震。但請看左圖最右邊：2025 年 4 月聯合健康集團 UNH，單純報酬模型看多 +2.9%，事後竟暴跌 -48.5%！單靠選股模型會踩雷——接下來交給 [組員 C]，看我們如何在 Stage 6 把選股與風控合體、成功救下這顆地雷！",
    )

    add_picture_fit(slide, figs["case_studies"], 0.48, 1.22, 12.373, 4.08, border=True)

    # 左下：正向命中摘要
    add_card(
        slide, 0.48, 5.42, 4.10, 1.56,
        "報酬模型命中代表案例",
        [
            [("SBUX (2024-07)：", True, THEME.green), ("預測 +2.6% → 實賺 +21.7%", False, None)],
            [("NVDA (2022-08)：", True, THEME.green), ("預測 -2.9% → 實跌 -18.1%", False, None)],
        ],
        accent=THEME.green, bg=THEME.green_bg, title_pt=12.0, body_pt=10.8, bullet_prefix="✓ ", space_after_pt=5.0,
    )

    # 中下：波動預警摘要
    add_card(
        slide, 4.76, 5.42, 4.10, 1.56,
        "波動預警拉響警報＆不誤報",
        [
            [("VLO / MU 劇震：", True, THEME.teal), ("事前預測 45% / 56% 領先預警百趴劇震。", False, None)],
            [("MRK 低波股：", True, THEME.navy), ("預測 15.3% vs 實波 8.8%，平靜股不誤殺。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, title_pt=12.0, body_pt=10.6, bullet_prefix="✓ ", space_after_pt=5.0,
    )

    # 右下：轉折伏筆框（導向 Stage 6）
    add_card(
        slide, 9.04, 5.42, 3.81, 1.56,
        "關鍵懸念 → 導向 Stage 6",
        [
            [("UNH (2025-04)：", True, THEME.red), ("報酬模型看多 +2.9%，事後暴跌 ", False, None), ("-48.5%", True, THEME.red), ("！", False, None)],
            [("下一階段實測：", True, THEME.amber), ("加入 LLM 語義紅燈＋波動預警，能否攔下這顆地雷？", False, None)],
        ],
        accent=THEME.red, bg=THEME.red_bg, border_color=THEME.red, title_pt=12.0, body_pt=10.4, space_after_pt=4.0,
    )


def build_p12_stage6_evolution(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 6｜策略演進與診斷",
        "從第一版硬踢除崩潰（SR 0.04）找病根，三項修正逆轉 22 組效率前緣",
        "12 / 18", active_stage=5, tag_color=THEME.amber,
        notes="[組員 C｜8:55-10:05] 進入全場最高潮 Stage 6 實戰回測！所有策略在 Close(t=0) 進場、因果 240 場分位、計入個股 10 bps 與 SPY 2 bps 及每日調倉費。我們非常誠實分享一個重要研究轉折：第一版我們直覺把高波動股『硬踢除』並固定放空 1 倍 SPY，結果中性 Sharpe 從 0.91 崩跌到 0.04！逐筆稽核發現兩大病根：誤殺了超額報酬達 2.4 倍的高波動贏家，且背負負 Beta 在 2023 牛市遭軋空。第二版改成事前 Beta-Neutral＋純報酬排序＋溫和縮倉後，請看下方效率前緣圖——紅叉瞬間逆襲成左上角的綠星與藍菱！",
    )

    # 上半部：第一版失敗診斷 vs 第二版三項修正
    add_card(
        slide, 0.48, 1.22, 5.92, 1.78,
        "第一版崩潰診斷（硬踢除＋1x SPY 放空 → SR 0.91 崩至 0.04）",
        [
            [("病根 1｜誤殺成長贏家：", True, THEME.red), ("遭踢除的 174 筆高波動候選，20d 平均超額報酬高達 ", False, None), ("+0.81%（放行組 2.4 倍）", True, THEME.red), ("。", False, None)],
            [("病根 2｜負 Beta 遭軋空：", True, THEME.red), ("剔除高 Beta 股卻放空 1.0x SPY，背負 -0.09~-0.13 淨空大盤，2023 牛市大賠 -15.2%。", False, None)],
        ],
        accent=THEME.red, bg=THEME.red_bg, title_pt=11.3, body_pt=10.3, bullet_prefix="✗ ", space_after_pt=4.0,
    )

    add_arrow_right(slide, 6.49, 1.94, 0.34, 0.34, THEME.green)

    add_card(
        slide, 6.91, 1.22, 5.94, 1.78,
        "第二版三項經濟學修正（全面逆轉至效率前緣左上角）",
        [
            [("① 事前 Beta-Neutral 動態對沖：", True, THEME.green), ("依事前 60d Beta 放空 SPY，實際 Beta 精準歸零至 +0.018。", False, None)],
            [("② 恢復純報酬排序 ＋ ③ 5d/20d 溫和縮倉：", True, THEME.green), ("改採 0.5x / 0.7x / 0.35x 縮倉保留贏家，僅對極端語義紅燈攔截。", False, None)],
        ],
        accent=THEME.green, bg=THEME.green_bg, title_pt=11.8, body_pt=10.3, bullet_prefix="✓ ", space_after_pt=4.0,
    )

    # 下半部：全 22 組策略效率前緣 + 邊際貢獻
    add_picture_fit(slide, figs["frontier"], 0.48, 3.10, 12.373, 3.90, border=True)


def build_p13_stage6_champions(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 6｜雙場景旗艦實績",
        "主動權益旗艦 MDD 腰斬（SR 1.21），市場中性旗艦嚴格零 Beta 創造純 Alpha",
        "13 / 18", active_stage=5, tag_color=THEME.green,
        notes="[組員 C｜10:05-11:15] 修正後，我們依資產管理兩大實務場景分化出兩套冠軍：上圖是主動權益旗艦 LO_R4_M2 對照大盤，扣費後 Sharpe 高達 1.212（真實美債口徑 1.098），最大回撤從大盤 -33.9% 腰斬至 -15.5%，尤其 2022 升息熊市大盤跌 -19.4%，我們逆勢大漲 +15.4%！2025 Post-Cutoff 獨立期也續賺 +7.95%、MDD 僅 -1.72%。下表同時對照市場中性冠軍 BN_L1_M2：實際 Beta 僅 +0.018 嚴格歸零，排除美股長牛紅利後仍創 0.983 Sharpe，全面勝過純量價基準。",
    )

    add_picture_fit(slide, figs["long_only"], 0.48, 1.20, 12.373, 3.74, border=True)

    # 底部：4 列精簡旗艦對照表
    headers = [
        "策略定位與名稱（2019–2025 扣費後）",
        "筆數 / 勝率",
        "實際 Beta",
        "Net SR (Rf=0 / T-Bill)",
        "年化淨報 / 波動",
        "最大回撤 MDD",
        "2022 熊市 / 2025 隔離期",
    ]
    rows = [
        ["主動多頭冠軍｜LO_R4_M2_FullRevised", "592 / 58.1%", "0.286", "1.212 / 1.098", "+11.59% / 9.41%", "-15.51% (腰斬)", "+15.41% / +7.95%"],
        ["市場中性冠軍｜BN_L1_M2_Embed", "679 / 51.4%", "+0.018 (歸零)", "0.983 / 0.953", "+6.95% / 7.09%", "-14.55%", "+21.6% / +0.47%"],
        ["中性純量價基準｜BN_L0_M0_Quant", "716 / 50.4%", "+0.011", "0.864 / 0.833", "+6.69% / 7.85%", "-18.51%", "遜於多模態 M2"],
        ["大盤買進持有｜S&P 500 Buy & Hold", "—", "1.000", "0.749 / 0.626", "+14.16% / 20.50%", "-33.92%", "-19.44% / +2.57%"],
    ]
    col_widths = [3.15, 1.25, 1.18, 1.75, 1.65, 1.45, 1.943]
    add_styled_table(slide, 0.48, 5.06, 12.373, 1.92, headers, rows, col_widths, highlight_rows=(0, 1), header_pt=9.8, cell_pt=9.6)


def build_p14_stage6_risk_recall(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 6｜風險 Recall 與真實避雷",
        "越致命抓越準：候選池劇震捕獲 79.2%，事前成功攔截 UNH -48.5% 暴雷！",
        "14 / 18", active_stage=6, tag_color=THEME.teal,
        notes="[組員 C｜11:15-12:15] 還記得剛才 P11 埋下的 UNH 懸念嗎？這頁直接揭曉答案！看上圖的因果混淆矩陣與最右邊的嚴重度樓梯圖：波動越極端，模型抓得越準——崩盤級劇震（≥50% RV）全體母體捕獲率 75%–84%，嚴重致命漏報全期僅 1.5%。在策略實際考慮買進的 679 筆候選池裡，劇震捕獲率更衝上 79.2%。最振奮的是，2025 Post-Cutoff 期間，我們的雙紅燈真的在事前攔截了 UNH（事後暴跌 -48.51%），也成功避開 2020 疫情初期的 MAR 與 BKNG！接下來交給 [組員 D] 進行壓力測試與嚴格統計檢定。",
    )

    add_picture_fit(slide, figs["risk_cm_a"], 0.48, 1.22, 12.373, 3.88, border=True)

    cards = [
        (
            "全體母體（n=3,022）｜致命漏報僅 1.5%",
            [[("因果 P80 準確率 ", False, None), ("80.5%", True, THEME.navy), ("、Specificity ", False, None), ("86.5%", True, THEME.navy), ("、Recall 56.7%（2.83x 隨機增益）。崩盤級（≥50% RV）捕獲率飆升至 ", False, None), ("75.4%–83.5%", True, THEME.teal), ("，致命漏報僅 46 筆（1.5%）。", False, None)]],
            THEME.navy, THEME.light_bg,
        ),
        (
            "679 筆實際候選池｜預警精準度更優",
            [[("在策略真正考慮買進的候選池內，20d_V3 之 P80 Recall 躍升至 ", False, None), ("64.0%", True, THEME.teal), ("（P85 61.1%），對極端劇震（≥50% RV）捕獲率高達 ", False, None), ("79.2% @P80 / 70.8% @P85", True, THEME.green), ("。", False, None)]],
            THEME.teal, THEME.teal_bg,
        ),
        (
            "真實暴雷事前攔截（回收 P11 伏筆！）",
            [[("2025 UNH（Post-Cutoff）：", True, THEME.red), ("紅燈成功攔截事後 ", False, None), ("-48.51% 暴跌（波動 78.3%）", True, THEME.red), ("！", False, None)],
             [("2020 疫情初期：", True, THEME.amber), ("同步預警萬豪 MAR（-22.4%）與 Booking BKNG（-12.0%）。", False, None)]],
            THEME.red, THEME.red_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.24, cw, 1.74, ct, cbody, accent=cacc, bg=cbg, border_color=THEME.red if i == 2 else None, title_pt=11.8, body_pt=10.4)


def build_p15_stage6_stress(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 6｜機制與壓力測試",
        "VIX 揭示高波動雙面刃，通過 2 倍滑價壓力測試與 P80/P85/P90 平滑高原",
        "15 / 18", active_stage=6, tag_color=THEME.slate,
        notes="[組員 D｜12:15-13:10] 謝謝 [組員 C]。策略好看之外，我們必須拷問：它在高交易成本、不同市場環境與不同門檻下還穩健嗎？左圖(a) 揭示了一個極美的金融經濟學機制：平靜市場（VIX<18）下高波動股是成長動能（均報 +0.89%）；恐慌市場（VIX≥25）驟降到 +0.07% 轉為尾部風險！中圖(b) 即使把滑價加倍，修正版仍穩守 0.62–0.69 正 Sharpe；右圖(c) 實際 Beta 全數收斂至綠色零 Beta 帶；且門檻從 P80 掃到 P90，冠軍 Sharpe 穩居 1.10–1.21 平滑高原，絕非單點調參巧合。",
    )

    add_picture_fit(slide, figs["vix_cost_beta"], 0.48, 1.24, 12.373, 3.80, border=True)

    cards = [
        (
            "VIX 狀態揭示高波動雙面刃",
            [[("平靜市（VIX<18）：", True, THEME.green), ("高波動股單筆中性淨報達 +0.89%（均值 2 倍），屬成長動能。", False, None)],
             [("恐慌市（VIX≥25）：", True, THEME.red), ("驟降至 +0.07%，轉為尾部風險 → 印證溫和縮倉優於硬踢除。", False, None)]],
            THEME.amber, THEME.warm_bg,
        ),
        (
            "2 倍滑價存活與中性化稽核",
            [[("摩擦成本加壓：", True, THEME.navy), ("單邊升至 20+2 bps 或對稱 10+10 bps，修正版仍穩守 ", False, None), ("0.62–0.69 正 Sharpe", True, THEME.green), ("。", False, None)],
             [("嚴格零 Beta：", True, THEME.teal), ("全部修正版實際 Beta 落於 ", False, None), ("+0.011 ~ +0.030", True, THEME.teal), (" 綠色中性帶。", False, None)]],
            THEME.navy, THEME.light_bg,
        ),
        (
            "P80 / P85 / P90 平滑高原（非參數孤島）",
            [[("跨門檻穩健：", True, THEME.green), ("LO_R4_M2 扣費 Sharpe 穩居 ", False, None), ("1.097–1.212", True, THEME.green), ("（全面勝大盤 0.749），MDD 鎖定 -14.7% ~ -15.7%。", False, None)],
             [("2025 獨立期：", True, THEME.teal), ("全門檻維持 +4.52% ~ +7.95% 正報酬（詳見 Backup B1）。", False, None)]],
            THEME.green, THEME.green_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.18, cw, 1.80, ct, cbody, accent=cacc, bg=cbg, title_pt=11.8, body_pt=10.2)


def build_p16_stage6_statsig(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Stage 6｜事前註冊統計檢定",
        "真實 3M 美債下雙冠軍 CAPM α 皆達 5% 顯著，Open(t=0) 存活且權重 7/7 折穩定",
        "16 / 18", active_stage=6, tag_color=THEME.red,
        notes="[組員 D｜13:10-14:20] 最後是我們最硬核的事前註冊統計總體檢——事前鎖定 seed=42、Newey-West lags=20、Block Bootstrap 5,000 次、DSR N=22，納入真實 3 個月美債利率（均 2.523%），且全案 60/60 自動化測試通過。結果看上圖：(a)(b) 雙冠軍不論 Excess Sharpe 或 CAPM alpha 都達 1%–5% 顯著（同期大盤反未達 5%）；(c) M2 選股前 10 大特徵有 9 項達 7/7 折符號一致，Embedding 主軸穩定貢獻；改用 Open(t=0) 進場雙冠軍也依然維持 5% 顯著。同時我們誠實報告檢定力邊界：6.4 年對高相關策略單獨 LW 差值尚未達 5%，AI 語義的顯著貢獻清楚落在 26 季 RankIC、IC 收斂、5d QLIKE 與雙冠軍 CAPM alpha。",
    )

    add_picture_fit(slide, figs["stat_sig"], 0.48, 1.20, 12.373, 4.00, border=True)

    cards = [
        (
            "真實 T-Bill（2.523%）下雙冠軍全達標",
            [[("LO_R4_M2：", True, THEME.green), ("SR 1.098 (NW p=0.0042)、", False, None), ("CAPM α=+6.66% (p=0.023)", True, THEME.green), ("、DSR 92.9%。", False, None)],
             [("BN_L1_M2：", True, THEME.navy), ("SR 0.953 (p=0.0288)、", False, None), ("CAPM α=+6.52% (p=0.040)", True, THEME.navy), (" 且零 Beta；同期大盤未達 5%。", False, None)]],
            THEME.green, THEME.green_bg,
        ),
        (
            "無執行時間差存活 ＋ 7/7 折可解釋性",
            [[("Open(t=0) 進場：", True, THEME.teal), ("剔除全部事件日收盤特徵，雙冠軍仍達 5% 顯著（p=0.014 / 0.046），純量價中性跌出顯著。", False, None)],
             [("特徵極度穩定：", True, THEME.navy), ("M2 前 10 大權重 ", False, None), ("9/10 達 7/7 折同號", True, THEME.navy), ("，Embedding 穩定貢獻。", False, None)]],
            THEME.teal, THEME.teal_bg,
        ),
        (
            "誠實學術邊界（6.4 年檢定力剖析）",
            [[("高度相關策略（ρ=0.91）之單獨 Ledoit-Wolf 差值達 5% 須 ΔSR≥0.33–0.73，目前屬方向一致但未達 5%。", False, None)],
             [("AI 語義顯著增量明確體現於：", True, THEME.amber), ("26 季 RankIC (p=0.030)、IC 收斂 (p=0.0002)、5d QLIKE (p=0.032) 與 CAPM α。", False, None)]],
            THEME.amber, THEME.warm_bg,
        ),
    ]
    cw = 3.96
    cgap = 0.246
    for i, (ct, cbody, cacc, cbg) in enumerate(cards):
        add_card(slide, 0.48 + i * (cw + cgap), 5.32, cw, 1.66, ct, cbody, accent=cacc, bg=cbg, title_pt=11.6, body_pt=10.0)


def build_p17_conclusions(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "核心研究貢獻總結",
        "回到最初的問題：法說會 AI 語義具備真實、穩定且可交易的實戰價值",
        "17 / 18", active_stage=None, tag_color=THEME.navy,
        notes="[組員 D｜14:20-15:00] 總結我們三大核心研究貢獻，完整回答開場的研究問題：第一，只花 $4.97 就建立高信度、去識別化且正交的雙軌 AI 語義引擎；第二，發現『時間尺度與任務分離』量化規律——語義走 20 日中慢速選股，波動預警靠短週期微結構與 5 日語義補強；第三，雙旗艦策略通過真實美債利率、2 倍滑價、門檻高原、Open(t=0) 進場與 2025 Post-Cutoff 多重考驗。",
    )

    pillars = [
        (
            "貢獻 1｜低成本高信度 AI 語義挖掘",
            "$4.97 USD",
            "4,412 場・重測 ρ = 0.992",
            [
                [("三層去識別化零殘留：", True, THEME.navy), ("杜絕 LLM 預訓練背題作弊，仍保有 0.91–0.94 商業本質相似度。", False, None)],
                [("雙軌正交互補（|ρ| ≤ 0.141）：", True, THEME.teal), ("LLM 抓管理層簡報/Q&A 落差（-8.65 分），Embedding 抓跨季話題漂移。", False, None)],
                [("盲測重現總經週期：", True, THEME.green), ("不給年份仍精準偵測 2020 疫情、2021 繁榮與 2025 關稅劇變。", False, None)],
            ],
            THEME.navy, THEME.light_bg,
        ),
        (
            "貢獻 2｜確立時間尺度與任務分離規律",
            "ICIR +44% · AUC 0.843",
            "20d 選股顯著・5d QLIKE p=0.032",
            [
                [("任務分離最優解：", True, THEME.green), ("低訊噪比報酬用 L2-Ridge 壓制過擬合；高訊噪比波動用對數目標＋集成。", False, None)],
                [("時間尺度分工：", True, THEME.navy), ("純量價走短線，AI 語義於 20 日將 26 季 RankIC 推入 5% 顯著、IC 波動降 23%。", False, None)],
                [("劇震攔截實證：", True, THEME.teal), ("候選池極端劇震捕獲 79.2%，致命漏報全期僅 1.5%，成功避開 UNH -48.5%。", False, None)],
            ],
            THEME.teal, THEME.teal_bg,
        ),
        (
            "貢獻 3｜雙旗艦通過最嚴實戰與計量審查",
            "CAPM α +6.66%",
            "真實 T-Bill 下雙冠軍 5% 顯著",
            [
                [("主動權益旗艦（LO_R4_M2）：", True, THEME.green), ("Excess SR 1.098、MDD 腰斬至 -15.51%，2022 熊市 +15.4%、2025 +8.0%。", False, None)],
                [("市場中性旗艦（BN_L1_M2）：", True, THEME.navy), ("實際 β = +0.018 嚴格歸零，Excess SR 0.953、純 α +6.52% 證明非大盤紅利。", False, None)],
                [("全方位穩健過關：", True, THEME.amber), ("2 倍滑價、P80/P85/P90 平滑高原、Open(t=0) 進場與 60/60 測試全數通過。", False, None)],
            ],
            THEME.green, THEME.green_bg,
        ),
    ]
    pw = 3.96
    pgap = 0.246
    for i, (p_title, p_big, p_sub, p_items, p_acc, p_bg) in enumerate(pillars):
        px = 0.48 + i * (pw + pgap)
        add_rect(slide, px, 1.26, pw, 4.78, fill_color=p_bg, line_color=p_acc, line_pt=1.35, rounded=True, radius=0.06)
        add_rect(slide, px, 1.26, pw, 0.48, fill_color=p_acc, line_color=None, rounded=True, radius=0.06)
        add_textbox(slide, px + 0.08, 1.32, pw - 0.16, 0.36, p_title, size_pt=11.5, color=THEME.white, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, px + 0.08, 1.84, pw - 0.16, 0.50, p_big, size_pt=22.0, color=p_acc, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, px + 0.08, 2.34, pw - 0.16, 0.30, p_sub, size_pt=10.2, color=THEME.muted, bold=True, align=PP_ALIGN.CENTER)
        add_rect(slide, px + 0.20, 2.70, pw - 0.40, 0.015, fill_color=THEME.border, line_color=None)
        b = slide.shapes.add_textbox(Inches(px + 0.14), Inches(2.80), Inches(pw - 0.28), Inches(3.14))
        tf_b = b.text_frame
        tf_b.word_wrap = True
        add_rich_paragraphs(tf_b, p_items, size_pt=10.5, space_after_pt=7.0, line_spacing=1.18, bullet_prefix="▪ ")

    # 底部一句話收束金句
    add_rect(slide, 0.48, 6.20, 12.373, 0.74, fill_color=THEME.navy, line_color=None, rounded=True, radius=0.08)
    add_textbox(
        slide, 0.68, 6.28, 11.97, 0.56,
        "核心啟示：AI 不需要追求神準猜價；只要在「零洩漏、控成本、懂經濟機制」的架構下，就能把文字訊號轉化為穩健的風險調整超額報酬。",
        size_pt=13.0, color=THEME.white, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )


def build_p18_limitations_future(prs: Presentation) -> None:
    slide = setup_content_slide(
        prs, "研究限制與未來展望",
        "誠實揭露四項研究邊界，勾勒下一階段即時量化投研系統藍圖",
        "18 / 18", active_stage=None, tag_color=THEME.slate,
        notes="[組員 D｜15:00-15:45] 最後我們也誠實揭露四項研究限制（包括現存成分股存活者偏差、2025 獨立期長度、ETF 借券費與 6.4 年檢定力限制），並提出三大落地方向：一是將我們發現的 VIX 雙面刃升級為『VIX 條件式波動縮倉』；二是擴展全歷史下市股與產業中性配對；三是打造成投研團隊即時法說會決策儀表板。以上是第 7 組的報告，感謝聆聽，歡迎評審與同學提問！（後面我們也準備了 4 頁 Backup 可即時回應技術問題）",
    )

    # 左欄：四項研究限制誠實揭露
    add_card(
        slide, 0.48, 1.28, 5.95, 4.42,
        "誠實揭露四項研究限制（Academic Rigor）",
        [
            [("1. 存活者偏差：", True, THEME.red), ("120 檔依現存 S&P 500 遴選、未納歷史下市股；已透過嚴格零 Beta 中性策略與同池 M2 vs M0 對照減緩影響。", False, None)],
            [("2. 2025 Post-Cutoff 長度有限：", True, THEME.amber), ("涵蓋 2025 年 1–5 月（223 場），且市場中性 BN_L1_M2 該期僅微賺 +0.47%，尚待長期季報追蹤。", False, None)],
            [("3. 風格集中與借券成本：", True, THEME.slate), ("2023 七巨頭集中環境下策略短暫回檔；放空 SPY 已計 2 bps 與 T-Bill，惟未額外扣除約 0.3%/年 ETF 借券費。", False, None)],
            [("4. 短樣本策略差值檢定力：", True, THEME.navy), ("6.4 年樣本下兩高度相關策略（ρ=0.91）單獨 LW Sharpe 差值尚未達 5% 雙尾顯著。", False, None)],
        ],
        accent=THEME.red, bg=THEME.warm_bg, border_color=RGBColor(230, 198, 158),
        title_pt=13.5, body_pt=11.0, space_after_pt=8.0,
    )

    # 右欄：三大未來延伸與實務落地
    add_card(
        slide, 6.88, 1.28, 5.97, 4.42,
        "三大實務落地與未來延伸藍圖（Next Steps）",
        [
            [("1. VIX 條件式動態波動縮倉：", True, THEME.green), ("直接運用 Stage 6「平靜期高波動＝成長 Alpha、恐慌期＝尾部風險」發現，僅於事前 VIX ≥ 20 啟動縮倉，兼顧中性高 Sharpe 與低 MDD。", False, None)],
            [("2. 全歷史 S&P 500 池 ＋ GICS 產業中性配對：", True, THEME.teal), ("納入歷史下市股徹底消除存活者偏差，並以產業中性多空配對緩解七巨頭風格集中風險。", False, None)],
            [("3. 即時法說會 AI 決策輔助儀表板：", True, THEME.navy), ("整合去識別化重點引文、五維語氣儀表板、跨季敘事偏移軌跡與 5d/20d 雙尺度紅燈，落地為投研團隊即時風控與選股系統。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, border_color=RGBColor(168, 214, 212),
        title_pt=13.5, body_pt=11.0, space_after_pt=9.0,
    )

    # 結尾致謝與 Q&A 橫幅
    add_rect(slide, 0.48, 5.94, 12.373, 1.02, fill_color=THEME.navy, line_color=None, rounded=True, radius=0.08)
    add_textbox(slide, 0.72, 6.02, 7.8, 0.46, "Thank You & Q&A｜歡迎提問指教", size_pt=21.0, color=THEME.white, bold=True)
    add_textbox(
        slide, 0.72, 6.50, 11.8, 0.36,
        "FinTech 第 7 組（彭莅翔、江孟霖、黃啟銜、黃文妤）  ｜  專案完整程式碼、60 項自動化測試與 4 頁技術 Backup 隨時備查",
        size_pt=10.8, color=RGBColor(175, 214, 232),
    )


# ==================== Backup 備用防禦頁（B1–B4） ====================
def build_b01_open_entry_and_thresholds(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Backup B1｜無時間差與門檻穩健性",
        "剔除全部收盤特徵改以 Open(t=0) 進場仍達 5% 顯著；P80/P85/P90 呈平滑高原",
        "Backup B1", active_stage=None, tag_color=THEME.muted,
        notes="[QA 備用｜應對『16:00 收盤價同時算特徵又成交』與『門檻是否過度調參』質疑] 上表徹底移除全部事件日收盤反應特徵並改於 Open(t=0) 進場，雙冠軍在真實 T-Bill 下依然達 5% 顯著（p=0.0139 與 p=0.0461），反觀純量價中性基準跌出顯著（p=0.1036）。下圖顯示 P80/P85/P90 跨門檻呈平滑高原，絕非參數孤島。",
    )

    headers = ["Open(t=0) 無時間差進場策略", "交易筆數", "Net SR (Rf=0 / T-Bill)", "年化淨報酬", "最大回撤 MDD", "NW t (雙尾 p)", "CAPM α (p)"]
    rows = [
        ["LO_R4_M2_Open（多頭冠軍）", "559", "1.027 / 0.914", "+9.81%", "-15.29%", "2.46 (p=0.0139**)", "+4.96% (p=0.081*)"],
        ["LO_R4_M0_Open_Quant（純量價）", "680", "0.901 / 0.786", "+8.76%", "-16.66%", "2.18 (p=0.0296**)", "+3.67% (p=0.177)"],
        ["BN_L1_M2_Open（中性冠軍）", "666", "0.837 / 0.804", "+6.43%", "-12.18%", "2.00 (p=0.0461**)", "+5.93% (p=0.064*)"],
        ["BN_L0_M0_Open（純量價中性）", "680", "0.715 / 0.684", "+5.64%", "-14.83%", "1.63 (p=0.1036 n.s.)", "+5.17% (p=0.136)"],
    ]
    col_widths = [2.95, 0.95, 1.75, 1.15, 1.30, 2.25, 2.023]
    add_styled_table(slide, 0.48, 1.24, 12.373, 1.92, headers, rows, col_widths, highlight_rows=(0, 2), header_pt=9.6, cell_pt=9.5)

    add_picture_fit(slide, figs["thresh_rob"], 0.48, 3.28, 12.373, 3.70, border=True)


def build_b02_roc_operating_points(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Backup B2｜ROC 與操作點切換",
        "不重訓 AUC 0.842 模型，放寬至 P65 即可使 Recall 躍升至 74.7%",
        "Backup B2", active_stage=None, tag_color=THEME.muted,
        notes="[QA 備用｜應對『Recall 51.8%–56.7% 為什麼不是 80%？』質疑] 這是典型操作點取捨：同一顆 AUC 0.842 模型完全不用重訓，只要把警戒線從 P85 放寬到 P65，Recall 立刻衝上 74.7%。但實戰投資組合若用 P65 會使誤報率暴增而誤傷成長贏家，因此選用 P85 是兼顧風險保護與報酬保留的最優平衡點。",
    )

    add_picture_fit(slide, figs["risk_cm_b"], 0.48, 1.26, 12.373, 4.10, border=True)

    add_card(
        slide, 0.48, 5.50, 12.373, 1.46,
        "為何實戰選用 P85 而非 P65？（模型排序力 vs. 實戰操作點取捨）",
        [
            [("模型本質排序力優異（AUC 0.842）：", True, THEME.navy), ("漏報過半（51.1%）僅緊鄰門檻灰色帶，68.7% 源自 2020 封城與 2022 升息等會後突發外生衝擊。", False, None)],
            [("即時切換靈敏度：", True, THEME.teal), ("若作純風控監控可調至 P65（Recall 74.7%）；實戰交易採 P85 係避免誤報倍增、壓低高波動成長贏家倉位。", False, None)],
        ],
        accent=THEME.teal, bg=THEME.teal_bg, title_pt=12.0, body_pt=10.6, bullet_prefix="▪ ", space_after_pt=5.0,
    )


def build_b03_beta_neutral_audit(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Backup B3｜市場中性完整稽核",
        "原版 L0–L3 vs. 修正版 Beta-Neutral 四象限對照（徹底修復 2023 負 Beta 拖累）",
        "Backup B3", active_stage=None, tag_color=THEME.muted,
        notes="[QA 備用｜應對『市場中性策略細節與逐年表現』提問] 左側完整呈現修正版如何消除負 Beta 拖累、把 2023 年虧損收斂並維持 2021/2022/2024/2025 正報酬；純選股中性 BN_L1_M2 創 0.983 Sharpe，極致防禦版 BN_R4_M2 更將 MDD 壓至全場最低 -12.27%。",
    )

    add_picture_fit(slide, figs["beta_neutral"], 0.48, 1.22, 8.75, 5.76, border=True)

    add_card(
        slide, 9.40, 1.24, 3.45, 2.75,
        "市場中性旗艦亮點",
        [
            [("BN_L1_M2（純 Alpha 冠軍）：", True, THEME.navy), ("SR 0.983 / 0.953、累積純超額 +53.81%、實際 β = +0.018。", False, None)],
            [("BN_R4_M2（極致防禦）：", True, THEME.teal), ("年化波動僅 5.28%、MDD 壓至全場最低 -12.27%。", False, None)],
            [("Overlay（SPX + BN_L1）：", True, THEME.green), ("疊加大盤年化衝上 +21.48%、SR 1.013。", False, None)],
        ],
        accent=THEME.navy, bg=THEME.light_bg, title_pt=12.0, body_pt=10.2, bullet_prefix="• ", space_after_pt=5.0,
    )

    add_card(
        slide, 9.40, 4.18, 3.45, 2.80,
        "2023 年異常修復機制",
        [
            [("原版紅線（Orig L3）：", True, THEME.red), ("因硬踢除高 Beta 成長股又放空 1x SPY，2023 大賠 -15.18%、回撤擴至 -23.4%。", False, None)],
            [("修正版（BN-R2 / R4）：", True, THEME.green), ("改用事前 60d Beta 動態對沖與溫和縮倉，2023 回檔減半，2024–2025 迅速回正。", False, None)],
        ],
        accent=THEME.green, bg=THEME.green_bg, title_pt=12.0, body_pt=10.2, bullet_prefix="• ", space_after_pt=5.0,
    )


def build_b04_math_shap_tests(prs: Presentation, figs: dict[str, Path]) -> None:
    slide = setup_content_slide(
        prs, "Backup B4｜數學公式、TreeSHAP 與工程驗證",
        "核心計量公式速查、波動模型 TreeSHAP 可解釋性與 60/60 自動化驗證",
        "Backup B4", active_stage=None, tag_color=THEME.muted,
        notes="[QA 備用｜應對數學公式、可解釋性與重現性追問] 左圖為波動模型 TreeSHAP，可清楚看到短週期歷史波動、大盤狀態與語義特徵皆具合理經濟方向；右側整理五大核心計量定義與全專案 60/60 自動化 pytest 驗證，確保任何組員都能一鍵完整重現。",
    )

    add_picture_fit(slide, figs["treeshap_vol"], 0.48, 1.24, 5.85, 5.72, border=True)

    add_card(
        slide, 6.52, 1.24, 6.33, 3.82,
        "核心數學定義速查卡",
        [
            [("1. 區段語義偏移：", True, THEME.navy), ("d_cos(u, v) = 1 − (uᵀv)/(‖u‖‖v‖)；過去四季質心偏移嚴格排除當季與未來。", False, None)],
            [("2. 波動 Jensen 無偏還原：", True, THEME.teal), ("σ̂ = exp(ln σ̂ + 0.5 · s²_tr)，其中殘差變異 s²_tr 僅於訓練視窗估計並截斷於 [0, 0.25]。", False, None)],
            [("3. 非對稱風險損失 QLIKE：", True, THEME.red), ("L_QLIKE = (σ²/σ̂²) − ln(σ²/σ̂²) − 1，對低估極端劇震施以重罰。", False, None)],
            [("4. 因果目標波動與扣費淨報：", True, THEME.green), ("s_t = clip(σ_tgt / σ̂_{p,t-1}, 0.35, 1.00) 不加槓桿；含單邊 10 bps、SPY 2 bps 與每日調倉費。", False, None)],
            [("5. 事前註冊計量檢定：", True, THEME.slate), ("Newey-West HAC (L=20)、Ledoit-Wolf 學生化區塊重抽樣 (b=20, B=5000)、DSR (N=22)。", False, None)],
        ],
        accent=THEME.navy, bg=THEME.light_bg, title_pt=12.5, body_pt=10.3, space_after_pt=6.0,
    )

    add_card(
        slide, 6.52, 5.22, 6.33, 1.74,
        "工程可重現性與自動化測試總覽（AGENTS.md 最高守則）",
        [
            [("60 / 60 pytest 全數通過：", True, THEME.green), ("涵蓋 Stage 0–6 零洩漏時間對齊、Purge Gap、因果分位、去識別化 0 殘留與統計檢定驗證。", False, None)],
            [("免重燒 API 一鍵重現：", True, THEME.navy), ("共享特徵資料包僅 ~85 MB（Stage 6 僅 21 MB），組員本機即可重跑全部訓練、回測與檢定。", False, None)],
        ],
        accent=THEME.green, bg=THEME.green_bg, title_pt=12.0, body_pt=10.4, bullet_prefix="✓ ", space_after_pt=5.0,
    )


# ==================== 主流程入口 ====================
def build_presentation(output_path: Path = PRESENTATION_PPTX_PATH) -> Path:
    """產出完整 22 頁（18 主簡報 + 4 Backup）可編輯 PowerPoint 簡報檔。"""
    figs = prepare_slide_figures()

    prs = Presentation()
    prs.slide_width = Inches(THEME.slide_w)
    prs.slide_height = Inches(THEME.slide_h)

    # Part 0: 開場與全景 (P1–P3)
    build_p01_cover(prs)
    build_p02_motivation(prs)
    build_p03_roadmap_kpi(prs)

    # Part 1: Stage 0–2 資料基盤與防洩漏 (P4–P5)
    build_p04_stage01_data(prs)
    build_p05_stage2_clean_align(prs)

    # Part 2: Stage 3 雙軌 AI 語義 (P6–P7)
    build_p06_stage3_arch(prs)
    build_p07_stage3_macro(prs, figs)

    # Part 3: Stage 4–5 跨尺度建模 (P8–P11)
    build_p08_stage45_walkforward(prs)
    build_p09_stage5_return(prs, figs)
    build_p10_stage5_volatility(prs, figs)
    build_p11_stage5_cases(prs, figs)

    # Part 4: Stage 6 回測、風控與統計檢定 (P12–P16)
    build_p12_stage6_evolution(prs, figs)
    build_p13_stage6_champions(prs, figs)
    build_p14_stage6_risk_recall(prs, figs)
    build_p15_stage6_stress(prs, figs)
    build_p16_stage6_statsig(prs, figs)

    # Part 5: 結論與未來展望 (P17–P18)
    build_p17_conclusions(prs)
    build_p18_limitations_future(prs)

    # Backup QA 防禦頁 (B1–B4)
    build_b01_open_entry_and_thresholds(prs, figs)
    build_b02_roc_operating_points(prs, figs)
    build_b03_beta_neutral_audit(prs, figs)
    build_b04_math_shap_tests(prs, figs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


if __name__ == "__main__":
    saved = build_presentation()
    print(f"[OK] Generated presentation: {saved} ({saved.stat().st_size / 1024:.1f} KB)")
