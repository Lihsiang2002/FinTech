"""簡報自動生成模組（src/17_build_presentation.py）之自動化檢核測試。

驗證項目：
1. 簡報成功輸出且可由 python-pptx 正確開啟，頁數嚴格為 22 頁（18 主簡報 + 4 Backup）。
2. 所有投影片元件邊界皆落在 16:9 畫布範圍內（零溢位）。
3. 所有內嵌圖片皆維持原始長寬比（相對誤差 < 2%，杜絕拉伸變形）。
4. 每頁皆包含口頭講稿（Speaker Notes），且關鍵實證數字無誤植。
"""

from __future__ import annotations

import importlib
from io import BytesIO
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from src.config import PRESENTATION_PPTX_PATH, SLIDE_FIGURES_DIR

build_presentation = importlib.import_module("src.17_build_presentation").build_presentation


def test_build_and_validate_presentation(tmp_path: Path) -> None:
    out_file = tmp_path / "test_deck.pptx"
    generated = build_presentation(out_file)
    assert generated.exists()
    assert generated.stat().st_size > 100_000

    # 驗證預裁切圖存在
    cropped_p9 = SLIDE_FIGURES_DIR / "fig_p9_horizon_ad.png"
    assert cropped_p9.exists()

    prs = Presentation(str(generated))
    assert len(prs.slides) == 22, f"預期 22 頁，實際 {len(prs.slides)} 頁"

    slide_w = prs.slide_width
    slide_h = prs.slide_height
    tol = int(slide_w * 0.005)  # 0.5% 邊界容差

    all_text_chunks: list[str] = []
    picture_count = 0

    for s_idx, slide in enumerate(prs.slides, start=1):
        # 每頁都須具備 Speaker Notes
        assert slide.has_notes_slide, f"第 {s_idx} 頁缺少 Speaker Notes"
        note_txt = slide.notes_slide.notes_text_frame.text.strip()
        assert len(note_txt) >= 20, f"第 {s_idx} 頁講稿過短"

        for shape in slide.shapes:
            # 邊界溢位檢核
            assert shape.left >= -tol, f"第 {s_idx} 頁元件左邊界溢位: {shape.left}"
            assert shape.top >= -tol, f"第 {s_idx} 頁元件上邊界溢位: {shape.top}"
            assert shape.left + shape.width <= slide_w + tol, (
                f"第 {s_idx} 頁元件右邊界溢位: {shape.left + shape.width} > {slide_w}"
            )
            assert shape.top + shape.height <= slide_h + tol, (
                f"第 {s_idx} 頁元件下邊界溢位: {shape.top + shape.height} > {slide_h}"
            )

            # 收集文字做關鍵數字稽核
            if shape.has_text_frame:
                all_text_chunks.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        all_text_chunks.append(cell.text)

            # 圖片長寬比保真檢核（零拉伸變形）
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                picture_count += 1
                with Image.open(BytesIO(shape.image.blob)) as im:
                    orig_ratio = im.width / im.height
                draw_ratio = shape.width / shape.height
                rel_err = abs(draw_ratio - orig_ratio) / orig_ratio
                assert rel_err < 0.02, (
                    f"第 {s_idx} 頁圖片長寬比失真: orig={orig_ratio:.3f}, draw={draw_ratio:.3f}"
                )

    assert picture_count == 13, f"預期內嵌 13 張實驗圖表（主簡報 9 + Backup 4），實際 {picture_count} 張"

    full_text = "\n".join(all_text_chunks)
    for token in ("$4.97", "0.843", "1.212", "0.953", "+6.66%", "+6.52%", "UNH", "79.2%", "60 / 60"):
        assert token in full_text, f"簡報內缺少關鍵實證數據: {token}"


def test_production_pptx_present() -> None:
    """確保專案根目錄之正式簡報檔已最新產出。"""
    assert PRESENTATION_PPTX_PATH.exists()
    prs = Presentation(str(PRESENTATION_PPTX_PATH))
    assert len(prs.slides) == 22
