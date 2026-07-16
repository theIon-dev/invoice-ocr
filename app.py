"""
发票智能识别系统 - 主程序
================================
把 OCR + LLM 提取 + Gradio 界面 + Excel 导出 全部串起来。

运行：
  python app.py
  然后浏览器打开 http://127.0.0.1:7860
"""
import os
import json
import gradio as gr
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

from src.ocr import OCR
from src.extractor import extract_invoice_fields, get_client


# ====== 全局初始化（只跑一次）======
print("🔧 正在初始化系统，请稍等（首次约 1 分钟）...")
OCR_ENGINE = OCR()
LLM_CLIENT = get_client()
print("✅ 系统就绪！打开浏览器开始使用。\n")


def process_invoice(image):
    """
    核心处理函数：图片 → OCR → LLM 提取 → 返回结果。
    Gradio 会调用这个函数。
    """
    if image is None:
        return "请先上传一张发票图片。", None, ""

    try:
        # ① OCR 识别
        ocr_text = OCR_ENGINE.recognize(image)

        # ② LLM 提取字段
        result = extract_invoice_fields(ocr_text, client=LLM_CLIENT)

        # ③ 格式化展示
        display = format_result(result, ocr_text)

        # ④ 同时导出 Excel
        excel_path = export_excel(result)

        return display, excel_path, ocr_text

    except Exception as e:
        return f"❌ 处理失败：{e}", None, ""


def format_result(result, ocr_text):
    """把提取结果格式化成 Markdown 表格展示"""
    if "_error" in result:
        return f"⚠️ {result['_error']}\n\n原始输出：\n{result.get('_raw', '')}"

    lines = ["## 🧾 识别结果\n"]
    lines.append("| 字段 | 值 |")
    lines.append("|------|-----|")
    for key, value in result.items():
        if key.startswith("_"):
            continue
        display_val = value if value is not None else "（未识别）"
        lines.append(f"| {key} | {display_val} |")

    return "\n".join(lines)


def export_excel(result):
    """把结果导出成 Excel 文件"""
    # 把字段转成横向一行（每个字段一列）
    wb = Workbook()
    ws = wb.active
    ws.title = "发票信息"

    # 表头
    headers = list(result.keys())
    ws.append(headers)
    # 数据行
    ws.append([str(result.get(h, "")) for h in headers])

    # 美化表头
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="FF6B35")
        cell.alignment = Alignment(horizontal="center")

    # 调整列宽
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)

    # 保存
    os.makedirs("output", exist_ok=True)
    filename = f"output/发票_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    wb.save(filename)
    return filename


def build_ui():
    """构建网页界面"""
    with gr.Blocks(title="发票智能识别系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🧾 发票智能识别系统\n"
            "上传发票图片，自动 OCR 识别 + LLM 提取关键字段。\n\n"
            "**流程**：图片 → OCR 认字 → LLM 理解提取 → 结构化输出"
        )

        with gr.Row():
            with gr.Column(scale=1):
                # 图片上传
                image_input = gr.Image(
                    label="上传发票图片",
                    type="filepath",
                    sources=["upload", "clipboard"],
                )
                submit_btn = gr.Button("🔍 开始识别", variant="primary")

            with gr.Column(scale=1):
                result_output = gr.Markdown(label="识别结果")
                excel_file = gr.File(label="📥 下载 Excel")

        # 可折叠的 OCR 原始文字（调试用）
        with gr.Accordion("📄 查看 OCR 原始文字（高级）", open=False):
            ocr_output = gr.Textbox(label="OCR 识别的原始文字", lines=10)

        # 绑定动作
        submit_btn.click(
            fn=process_invoice,
            inputs=[image_input],
            outputs=[result_output, excel_file, ocr_output],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7861)
