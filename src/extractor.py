"""
LLM 字段提取模块
================================
把 OCR 识别出的"杂乱文字"，用 LLM 转成"结构化 JSON"。

这是发票识别的灵魂模块：
  OCR 只能"认字"，但认出来的文字是乱的（购买方/销售方位置不固定、格式多样）
  LLM 能"理解"，知道哪段是购买方、哪个数字是总额

关键技术：
  - 让大模型输出 JSON 格式（结构化）而不是自由文本
  - 用明确的 Prompt 指定要提取哪些字段
  - 处理大模型可能返回的格式问题（多余文字、代码块标记等）
"""
import os
import json
import re
from dotenv import load_dotenv
from openai import OpenAI


# 要从发票里提取的字段定义（告诉大模型：我要这些）
INVOICE_FIELDS = {
    "发票类型": "发票的完整名称，如'增值税电子普通发票'",
    "发票代码": "发票代码（数字）",
    "发票号码": "发票号码（数字）",
    "开票日期": "格式 YYYY-MM-DD",
    "购买方名称": "购买方（受票方）的公司名称",
    "购买方税号": "购买方纳税人识别号",
    "销售方名称": "销售方（开票方）的公司名称",
    "销售方税号": "销售方纳税人识别号",
    "金额": "不含税金额（数字）",
    "税额": "税额（数字）",
    "价税合计": "价税合计总额（数字）",
    "大写金额": "价税合计的大写金额",
}


def get_client():
    """创建 DeepSeek 客户端（复用税务项目的配置）"""
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("❌ 没找到 DEEPSEEK_API_KEY，请检查 .env")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def build_extract_prompt(ocr_text):
    """
    构造字段提取的提示词。
    这是 Prompt 工程的核心——明确告诉模型要什么、怎么给。
    """
    # 把字段定义拼成文字
    fields_desc = "\n".join(
        [f'  - "{k}": {v}' for k, v in INVOICE_FIELDS.items()]
    )

    prompt = f"""你是一个专业的发票信息提取助手。请从下面这段发票 OCR 识别文字中，提取出指定字段。

要求：
1. 严格按照 JSON 格式输出，不要输出任何其他内容（不要解释、不要代码块标记）
2. 每个字段的值尽量准确，数字不要带单位（如不要写"10000元"，写 10000）
3. 如果某个字段在文字中找不到，对应值填 null
4. 日期统一格式化为 YYYY-MM-DD

需要提取的字段：
{fields_desc}

发票 OCR 识别文字：
---
{ocr_text}
---

请直接输出 JSON："""
    return prompt


def extract_invoice_fields(ocr_text, client=None):
    """
    从 OCR 文字中提取发票字段。

    参数：
      ocr_text - OCR 识别出的原始文字
      client   - DeepSeek 客户端（不传则自动创建）

    返回：
      字典，包含提取出的字段。例如：
      {"发票类型": "增值税电子普通发票", "价税合计": 10000.00, ...}
    """
    if client is None:
        client = get_client()

    prompt = build_extract_prompt(ocr_text)

    # 调用大模型
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是发票信息提取专家，只输出 JSON。"},
            {"role": "user", "content": prompt},
        ],
        # temperature=0 让输出更稳定（减少随机性）
        temperature=0,
    )

    raw_output = response.choices[0].message.content.strip()

    # 大模型有时会画蛇添足，用 ```json ... ``` 包裹，要清理掉
    cleaned = clean_json_output(raw_output)

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"⚠️ JSON 解析失败: {e}")
        print(f"原始输出: {raw_output[:200]}")
        # 兜底：返回原始输出，不让程序崩
        return {"_raw": raw_output, "_error": "JSON 解析失败"}

    return result


def clean_json_output(text):
    """
    清理大模型输出里可能的杂质：
      - ```json ... ``` 代码块标记
      - 前后的多余文字
    """
    # 去掉 ```json 和 ```
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # 找到第一个 { 到最后一个 }，只保留这部分（防止前后多余文字）
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return text.strip()


# ====== 测试代码 ======
if __name__ == "__main__":
    print("=" * 50)
    print("LLM 字段提取模块测试")
    print("=" * 50)

    # 读测试用发票文字
    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "samples", "sample_invoice_text.txt"
    )
    with open(sample_path, "r", encoding="utf-8") as f:
        ocr_text = f.read()

    print("\n📄 输入（OCR 识别文字）：")
    print(ocr_text[:150] + "...\n")

    print("🔄 正在用 LLM 提取字段...\n")
    result = extract_invoice_fields(ocr_text)

    print("✅ 提取结果（JSON）：")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n" + "=" * 50)
    print("看上面：杂乱的发票文字，被精准转成结构化字段了！")
    print("=" * 50)
